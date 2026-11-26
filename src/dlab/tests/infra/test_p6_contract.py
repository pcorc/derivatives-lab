"""Phase 6 exit criteria, end to end (lead integration acceptance test, gate G10).

Written from the Phase 6 interface contract text (§0.1, §0.2, §0.5, §11, Appendix A), not from the builders'
tests. It checks, through the public package exports:

* **R1** for the kernels of the §0.5 R1 scope: all-0-d input gives Python floats; a (1,) input stays (1,);
  an (n,) input gives (n,);
* **D-inf**: ±inf in a numeric input raises ValueError naming the argument, for the public functions of
  every Phase 6 package, except the named exemptions of §0.2 (a law's pdf / logpdf / cdf / sf accept
  x = ±inf and return the exact limits; its ppf accepts u ∈ {0, 1} and returns the support ends);
* **D-measure** at the pricing seams (``law_price``, ``forecast_value``) and **R3**: ``seed=None`` records
  the drawn entropy in ``diagnostics["seed"]`` and ``seed=diagnostics["seed"]`` replays bit for bit; a
  Generator is recorded as "generator";
* the **unchanged signatures** of ``statarb.hedge_ratios._engle_granger``, ``structures.roll.solve_plug``
  and ``structures.pricing.deep_leg_check`` (§0.6, §10.2);
* **VolModel conformance** of ``GarchModel`` and ``EWMAModel`` (§5.1);
* the **Appendix A goldens**, re-asserted from ``_p6_oracle`` (oracle values computed inside this test);
* **point in time** (§0.5 PIT rule (6)): every point-in-time component — the evaluator and the GARCH / EWMA /
  Param forecasters through it, ``ModelProvider``, ``RFSVForecaster`` (trailing H) / ``RFSVProvider``, the
  AR / HAR forecasters, VRP, ``vrp_rows``, ``trailing_spot_vol_beta``, ``rolling_ols`` — passes both a
  future-perturbation check (data after t₀ replaced; every output with origin ≤ t₀ unchanged at
  atol 1e-15, rtol 0) and an append check (sample extended; earlier origins unchanged);
* the evaluation ``point_in_time`` rule (VF7): an RFSV forecaster with ``"full_sample"`` parameter
  provenance under ``lookahead=None`` gives ``point_in_time`` False;
* the **VF12 session rule** on a 21:00Z-stamped series.

Sources: Phase 6 interface contract §0.1 (R1, R3), §0.2 (D-inf, D-measure and its named exemptions), §0.3
VF7 / VF12 / RF7, §0.5 (PIT rules), §0.6, §5.1, §10.2, §11 ("tests/infra/test_p6_contract.py"),
Appendix A; ERRATA GV-07, GV-10, GV-11, GV-15, GV-23, GV-24–GV-26, HP-21, MS-32, RV-02, RV-03, RV-05,
RV-15, RV-20, RV-25, GV-05.
"""
from __future__ import annotations

import inspect
import math
import re
from collections.abc import Mapping

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from dlab import distributions as Di
from dlab import econometrics as E
from dlab import measures as M
from dlab import roughvol as R
from dlab import volforecast as V
from dlab.core.result import PricingResult
from dlab.data import ReturnSeries, RVSeries, synthetic
from dlab.greeks import bsm
from dlab.greeks import shadow as SH
from dlab.greeks import surfaces as SF
from dlab.roughvol import bias as RBI
from dlab.roughvol import forecast as RF
from dlab.roughvol import longmemory as RL
from dlab.roughvol import rfsv as RS
from dlab.roughvol import scaling as RSC
from dlab.structures.ladder import QuoteLadder
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD
from dlab.tests._p6_oracle import econ as OE
from dlab.tests._p6_oracle import evaluation as OEV
from dlab.tests._p6_oracle import garch as OG
from dlab.tests._p6_oracle import greeks_ladder as OGL
from dlab.tests._p6_oracle import roughvol as OR
from dlab.volforecast import ewma as VE
from dlab.volforecast import garch as G

GP = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
EXACT = {"atol": 1e-15, "rtol": 0.0}


def _same(actual, expected, label=None):
    """PIT equality: identical NaN pattern, finite cells equal at atol 1e-15, rtol 0 (§0.5 rule (6))."""
    a, e = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert a.shape == e.shape, (label, a.shape, e.shape)
    assert np.array_equal(np.isnan(a), np.isnan(e)), (label, "NaN pattern differs")
    fin = ~np.isnan(e)
    assert_close(a[fin], e[fin], **EXACT, label=label)


def _days(n: int, start: str = "2023-01-02") -> np.ndarray:
    return np.busday_offset(start, np.arange(n), roll="forward").astype("datetime64[D]")


def _garch_returns(n: int, seed: int) -> np.ndarray:
    return np.asarray(OEV.simulate_garch11(1e-6, 0.08, 0.90, n, np.random.default_rng(seed))[0])


def _rv(n: int, seed: int) -> np.ndarray:
    """Daily RV of an oracle RFSV-like log-σ path (oracle Davies-Harte fGn, H .14): positive, < 0.01."""
    rng = np.random.default_rng(seed)
    x = OR.fgn_davies_harte(n, 0.14, rng=rng)[0]
    log_sigma = math.log(0.01) + 0.3 * np.cumsum(x) * 0.2
    return np.exp(2.0 * (log_sigma - 0.05 * (log_sigma - log_sigma.mean())))


# --------------------------------------------------------------------------------------------- #
# R1: kernels of the §0.5 R1 scope
# --------------------------------------------------------------------------------------------- #
_SPEC = V.GarchSpec(o=1)
_GJR = {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90}
R1_KERNELS = {
    "Normal.pdf": (lambda x: Di.Normal().pdf(x), 0.3),
    "Normal.logpdf": (lambda x: Di.Normal().logpdf(x), 0.3),
    "Laplace.cdf": (lambda x: Di.Laplace().cdf(x), 0.3),
    "Laplace.sf": (lambda x: Di.Laplace().sf(x), 0.3),
    "TruncatedStudentT.ppf": (lambda u: Di.TruncatedStudentT(nu=4.0).ppf(u), 0.3),
    "Laplace.mgf": (lambda u: Di.Laplace().mgf(u), 0.3),
    "Normal.log_mgf": (lambda u: Di.Normal().log_mgf(u), 0.3),
    "std_normal_logpdf": (Di.std_normal_logpdf, 0.3),
    "std_t_logpdf": (lambda z: Di.std_t_logpdf(z, 5.0), 0.3),
    "law_price": (lambda K: Di.law_price(100.0, K, 0.5, 0.03, 0.2, 0.01, law=Di.Laplace()).price,
                  110.0),
    "qlike": (lambda f: V.qlike(1e-4, f), 1.2e-4),
    "mse": (lambda f: V.mse(1e-4, f), 1.2e-4),
    "parkinson_variance": (lambda h: V.parkinson_variance(h, 99.0), 101.0),
    "news_impact": (lambda e: G.news_impact(_SPEC, _GJR, e), 0.01),
    "ewma_weights": (lambda n: VE.ewma_weights(0.94, n), 3),
    "mackinnon_pvalue": (lambda s: E.mackinnon_pvalue(s), -2.5),
    "fbm_cov": (lambda t: R.fbm_cov(t, 2.0, 0.14), 1.5),
    "fgn_autocov": (lambda k: R.fgn_autocov(k, 0.14), 2),
    "fou_autocov": (lambda lag: R.fou_autocov(lag, H=0.53, nu=0.3, alpha=0.5), 5.0),
    "fou_variance": (lambda H: RS.fou_variance(H=H, nu=0.3, alpha=0.5), 0.53),
    "m2_model": (lambda lag: R.m2_model(lag, H=0.53, nu=0.3, alpha=0.5), 5.0),
    "c_H": (R.c_H, 0.14),
    "f_theta": (lambda th: R.f_theta(th, 0.14), 0.1),
    "m_delta": (lambda lag: RBI.m_delta(lag, window=1 / 24, H=0.14, alpha=0.3), 5.0),
}


@pytest.mark.parametrize("name", sorted(R1_KERNELS))
def test_r1_kernels_scalar_float_and_shape_preserving(name):
    f, x = R1_KERNELS[name]
    out = f(x)
    assert type(out) is float, (name, type(out))
    for shape in ((1,), (3,), (2, 2)):
        arr = np.full(shape, x, dtype=type(x)) if isinstance(x, int) else np.full(shape, float(x))
        res = f(arr)
        assert isinstance(res, np.ndarray) and res.shape == shape, (name, shape, np.shape(res))
        assert_close(res, np.full(shape, out), rtol=1e-14, atol=0.0, label=name)


def test_r1_fracdiff_weights_trailing_weight_axis():
    """§0.5 R1 over d; the weights form a trailing axis of length n (B7 deviation, recorded)."""
    w = RL.fracdiff_weights(0.4, 5)
    assert isinstance(w, np.ndarray) and w.shape == (5,)
    w2 = RL.fracdiff_weights(np.array([0.4, 0.2]), 5)
    assert w2.shape == (2, 5)
    assert_close(w2[0], w, **EXACT)
    assert_close(w, OR.fracdiff_weights(0.4, 5), rtol=1e-14, atol=0.0)


def test_r1_kernels_propagate_nan_cell_by_cell():
    for name in ("Normal.pdf", "qlike", "fgn_autocov", "c_H", "f_theta"):
        f, x = R1_KERNELS[name]
        res = f(np.array([float(x), np.nan]))
        assert np.isfinite(res[0]) and np.isnan(res[1]), name


# --------------------------------------------------------------------------------------------- #
# D-inf and its named exemptions
# --------------------------------------------------------------------------------------------- #
def _with(arr, v, i=3):
    a = np.array(arr, dtype=float)
    a.flat[i] = v
    return a


_RNG = np.random.default_rng(1)
_X = _RNG.standard_normal(300)
_Y = 0.5 * _X + _RNG.standard_normal(300)
_XM = np.column_stack([np.ones(300), _X])
_R = _garch_returns(400, 3)
_LAD_K, _LAD_C = OGL.ladder_nodes(0.70, 1.50, 0.05)
_MK = OGL.MOCK
_LAD = dict(spot=_MK["spot"], r=_MK["r"], q=_MK["q"], T=_MK["T"])
_PR = bsm.price(100.0, 100.0, 0.5, 0.03, 0.2, greeks=True, order=2).greeks

D_INF = {
    # econometrics
    "ols.y": (lambda v: E.ols(_with(_Y, v), _XM), "y"),
    "ols.X": (lambda v: E.ols(_Y, _with(_XM, v, 7)), "X"),
    "rolling_ols.y": (lambda v: E.rolling_ols(_with(_Y, v), _X, window=50), "y"),
    "long_run_cov.Z": (lambda v: E.long_run_cov(_with(_X, v), 2), "Z"),
    "sample_cov.X": (lambda v: E.sample_cov(_with(_XM[:, 1:], v)), "X"),
    "ewma_cov.X": (lambda v: E.ewma_cov(_with(_XM[:, 1:], v)), "X"),
    "psd_repair.S": (lambda v: E.psd_repair(_with(np.eye(3), v, 1)), "S"),
    "adf.x": (lambda v: E.adf(_with(np.cumsum(_X), v)), "x"),
    "kpss.x": (lambda v: E.kpss(_with(_X, v)), "x"),
    "ljung_box.x": (lambda v: E.ljung_box(_with(_X, v)), "x"),
    "arch_lm.resid": (lambda v: E.arch_lm(_with(_X, v)), "resid"),
    "engle_granger.y": (lambda v: E.engle_granger(_with(np.cumsum(_Y), v), np.cumsum(_X)), "y"),
    "acf.x": (lambda v: E.acf(_with(_X, v), 5), "x"),
    "yule_walker.x": (lambda v: E.yule_walker(_with(_X, v), 2), "x"),
    "mackinnon_pvalue.stat": (lambda v: E.mackinnon_pvalue(v), "stat"),
    "spec_search.returns": (lambda v: E.spec_search(_with(_R, v), p_grid=(1,), q_grid=(1,)),
                            "returns"),
    # distributions
    "law_price.S": (lambda v: Di.law_price(v, 100.0, 0.5, 0.03, 0.2, law=Di.Laplace()), "S"),
    "law_price.K": (lambda v: Di.law_price(100.0, v, 0.5, 0.03, 0.2, law=Di.Laplace()), "K"),
    "law_price.sigma": (lambda v: Di.law_price(100.0, 100.0, 0.5, 0.03, v, law=Di.Normal()),
                        "sigma"),
    "law_smile.K": (lambda v: Di.law_smile(Di.Laplace(), 100.0, np.array([90.0, v]), 0.5, 0.03,
                                           0.2), "K"),
    "StudentT.nu": (lambda v: Di.StudentT(nu=v), "nu"),
    # volforecast
    "garch.fit.returns": (lambda v: G.fit(_with(_R, v)), "returns"),
    "garch.filter_variance.returns": (lambda v: G.filter_variance(_with(_R, v), V.GarchSpec(), GP),
                                      "returns"),
    "garch.simulate.params": (lambda v: G.simulate(V.GarchSpec(), {**GP, "omega": v}, 10),
                              "params"),
    "ewma_variance.returns": (lambda v: V.ewma_variance(_with(_R, v)), "returns"),
    "qlike.forecast": (lambda v: V.qlike(1e-4, v), "forecast"),
    "mse.proxy": (lambda v: V.mse(v, 1e-4), "proxy"),
    "parkinson_variance.high": (lambda v: V.parkinson_variance(v, 99.0), "high"),
    "mincer_zarnowitz.proxy": (lambda v: V.mincer_zarnowitz(_with(np.abs(_X[:50]) + 0.1, v),
                                                            np.abs(_Y[:50]) + 0.1), "proxy"),
    "diebold_mariano.loss1": (lambda v: V.diebold_mariano(_with(_X[:50], v), _Y[:50]), "loss1"),
    "ConstantVarianceProvider.var_per_session": (
        lambda v: V.ConstantVarianceProvider(var_per_session=v), "var_per_session"),
    "forecast_value.S": (lambda v: V.forecast_value(
        v, 100.0, 30 / 365, 0.04, V.ConstantVarianceProvider(var_per_session=1e-4).forecast(
            "2026-11-24", 5), sessions=5), "S"),
    # roughvol
    "simulate_fgn.H": (lambda v: R.simulate_fgn(64, v), "H"),
    "simulate_rfsv.nu": (lambda v: R.simulate_rfsv(10, H=0.14, nu=v, alpha=0.01, m=-4.6), "nu"),
    "fit_scaling.x": (lambda v: R.fit_scaling(_with(np.cumsum(_X), v), input_scale="log_sigma"), "x"),
    "kernel_weights.H": (lambda v: R.kernel_weights(v, 5), "H"),
    "c_H.H": (lambda v: R.c_H(v), "H"),
    "f_theta.theta": (lambda v: R.f_theta(v, 0.14), "theta"),
    "fbm_cov.t": (lambda v: R.fbm_cov(v, 1.0, 0.14), "t"),
    "fgn_autocov.H": (lambda v: R.fgn_autocov(1, v), "H"),
    "fou_autocov.nu": (lambda v: R.fou_autocov(1.0, H=0.53, nu=v, alpha=0.5), "nu"),
    "fracdiff.x": (lambda v: R.fracdiff(_with(_X, v)), "x"),
    "acf_bartlett.x": (lambda v: R.acf_bartlett(_with(_X, v), 5), "x"),
    "prepare_rv.rv": (lambda v: R.prepare_rv(_with(np.full(50, 1e-4), v)), "rv"),
    "predict_variance.log_rv": (lambda v: RF.predict_variance(_with(np.full(50, -9.0), v), H=0.14,
                                                              nu_log_sigma=0.3, delta=1), "log_rv"),
    "p_ratio.y_target": (lambda v: R.p_ratio(_with(_X[:20], v), _Y[:20]), "y_target"),
    # greeks / ladder
    "option_surface.S_grid": (lambda v: SF.option_surface(np.array([90.0, v]), 100.0, 0.5, 0.03,
                                                          0.2, y_axis="tau", y_grid=[0.5]), "S_grid"),
    "shadow_greeks.beta": (lambda v: SH.shadow_greeks(_PR, spot=100.0, beta=v), "beta"),
    "trailing_spot_vol_beta.spot": (lambda v: SH.trailing_spot_vol_beta(
        _with(100.0 + np.cumsum(_X[:100]) * 0.1, v), 0.2 + 0.001 * np.cumsum(_Y[:100]), window=20),
        "spot"),
    "QuoteLadder.calls": (lambda v: QuoteLadder(strikes=_LAD_K, calls=_with(_LAD_C, v), **_LAD),
                          "calls"),
    "QuoteLadder.spot": (lambda v: QuoteLadder(strikes=_LAD_K, calls=_LAD_C,
                                               **{**_LAD, "spot": v}), "spot"),
}


@pytest.mark.parametrize("name", sorted(D_INF))
@pytest.mark.parametrize("v", [math.inf, -math.inf], ids=["+inf", "-inf"])
def test_d_inf_raises_naming_the_argument(name, v):
    f, arg = D_INF[name]
    with pytest.raises(ValueError) as exc:
        f(v)
    msg = str(exc.value)
    assert re.search(rf"(^|[^\w]){re.escape(arg)}\b", msg), (arg, msg)   # names the argument
    assert "inf" in msg.lower(), msg                                       # ... and says why


def test_d_inf_named_exemptions_for_laws():
    """§0.2: a law's pdf / logpdf / cdf / sf at ±inf give the exact limits; ppf at u ∈ {0, 1} gives
    the support ends (±inf, ±c for the truncated t)."""
    inf = math.inf
    for law in (Di.Normal(), Di.Laplace(), Di.StudentT(nu=5.0), Di.TruncatedStudentT(nu=4.0)):
        nm = type(law).__name__
        assert law.pdf(inf) == 0.0 and law.pdf(-inf) == 0.0, nm
        assert law.logpdf(inf) == -inf and law.logpdf(-inf) == -inf, nm
        assert law.cdf(inf) == 1.0 and law.cdf(-inf) == 0.0, nm
        assert law.sf(inf) == 0.0 and law.sf(-inf) == 1.0, nm
    assert Di.Normal().ppf(0.0) == -inf and Di.Normal().ppf(1.0) == inf
    tt = Di.TruncatedStudentT(nu=4.0)
    assert_close(tt.ppf(0.0), -tt.truncation_sd, rtol=1e-12, atol=0.0)
    assert_close(tt.ppf(1.0), tt.truncation_sd, rtol=1e-12, atol=0.0)
    with pytest.raises(ValueError, match="u"):
        Di.Normal().ppf(1.5)


# --------------------------------------------------------------------------------------------- #
# D-measure at the pricing seams (§0.2, §0.5)
# --------------------------------------------------------------------------------------------- #
def test_d_measure_pricing_seams_set_measure_and_model_id():
    laws = {"normal": Di.Normal(), "laplace": Di.Laplace(),
            "t_trunc": Di.TruncatedStudentT(nu=4.0),
            "poisson_normal_mixture": Di.PoissonNormalMixture.from_merton(
                lam=1.0, mu_j=-0.05, delta=0.1, sigma_d=0.2, T=0.5)}
    for name, law in laws.items():
        res = Di.law_price(100.0, 105.0, 0.5, 0.03, 0.2, 0.01, law=law)
        assert isinstance(res, PricingResult)
        assert res.measure == f"Q-model:law:{law.name}" and res.model_id == f"law:{law.name}", name
    for fr in (V.ConstantVarianceProvider(var_per_session=1e-4).forecast("2026-11-24", 5),
               G.forecast_with_params(_R, V.GarchSpec(), GP, 5)):
        res = V.forecast_value(100.0, 100.0, 30 / 365, 0.04, fr, sessions=5)
        assert res.measure == fr.measure == "P-forecast:" + fr.model_id
        assert res.model_id == "black_scholes:forecast_bridge"
    # the ladder pricer labels every seam output "Q-model:quote_ladder_sticky_strike" (QL5)
    from dlab.structures.ladder import LadderPricer
    lp = LadderPricer(ladder=QuoteLadder(strikes=_LAD_K, calls=_LAD_C, **_LAD))
    out = lp.price(np.array([700.0, 760.0]), "call")
    assert getattr(out, "measure", lp.measure) == "Q-model:quote_ladder_sticky_strike"
    assert lp.pricer_spec().measure == "Q-model:quote_ladder_sticky_strike"


# --------------------------------------------------------------------------------------------- #
# R3: seeds
# --------------------------------------------------------------------------------------------- #
SEEDED = {
    "simulate_fgn": (lambda seed: R.simulate_fgn(64, 0.14, seed=seed), "increments"),
    "simulate_rfsv": (lambda seed: R.simulate_rfsv(20, H=0.14, nu=0.3, alpha=0.01, m=-4.6,
                                                   seed=seed), "log_sigma"),
    "garch.simulate": (lambda seed: G.simulate(V.GarchSpec(), GP, 30, seed=seed), "returns"),
}


@pytest.mark.parametrize("name", sorted(SEEDED))
def test_r3_seed_none_records_entropy_and_replays(name):
    f, field = SEEDED[name]
    a = f(None)
    seed = a.diagnostics["seed"]
    assert isinstance(seed, int), (name, seed)
    b = f(seed)
    assert_close(np.asarray(getattr(b, field)), np.asarray(getattr(a, field)), **EXACT)
    d0 = f(0)
    assert d0.diagnostics["seed"] == 0
    g = f(np.random.default_rng(5))
    assert g.diagnostics["seed"] == "generator", (name, g.diagnostics["seed"])


# --------------------------------------------------------------------------------------------- #
# frozen Phase 4 / 5 signatures (§0.6, §10.2) and VolModel conformance (§5.1)
# --------------------------------------------------------------------------------------------- #
def _params(f):
    return [(p.name, p.kind.name, p.default) for p in inspect.signature(f).parameters.values()]


def test_engle_granger_solve_plug_and_deep_leg_check_signatures_are_unchanged():
    from dlab.greeks.units import ConventionSet
    from dlab.statarb.hedge_ratios import _engle_granger
    from dlab.structures import _schema as SC
    from dlab.structures.pricing import deep_leg_check
    from dlab.structures.roll import solve_plug
    E_ = inspect.Parameter.empty
    assert _params(_engle_granger) == [("resid", "POSITIONAL_OR_KEYWORD", E_),
                                       ("lags", "POSITIONAL_OR_KEYWORD", 1)]
    sp = _params(solve_plug)
    assert sp[:2] == [("terms", "POSITIONAL_OR_KEYWORD", E_), ("pricer", "POSITIONAL_OR_KEYWORD", E_)]
    assert [(n, k) for n, k, _ in sp[2:]] == [(n, "KEYWORD_ONLY") for n in (
        "bracket", "xtol", "greeks", "order", "conventions", "on_deep_leg")]
    d = {n: v for n, _, v in sp}
    assert d["bracket"] == SC.DEFAULT_BRACKET and d["xtol"] == SC.DEFAULT_XTOL
    assert d["greeks"] is False and d["order"] == 1 and d["on_deep_leg"] == "raise"
    assert d["conventions"] == ConventionSet()
    assert _params(deep_leg_check) == [("pricer", "POSITIONAL_OR_KEYWORD", E_),
                                       ("strike", "POSITIONAL_OR_KEYWORD", E_),
                                       ("role", "KEYWORD_ONLY", "deep")]


@pytest.mark.parametrize("model", [V.GarchModel(), V.GarchModel(V.GarchSpec(o=1)), V.EWMAModel()],
                         ids=["garch11", "gjr11", "ewma"])
def test_volmodel_conformance(model):
    assert isinstance(model, V.VolModel)
    assert isinstance(model.model_id, str) and model.model_id
    fit = model.fit(_R)
    assert isinstance(fit, V.FitResult) and fit.measure == "P"
    flt = model.filter(_R, fit.params)
    assert isinstance(flt, V.FilterResult)
    fc = model.forecast(fit, 5)
    assert isinstance(fc, V.ForecastResult) and fc.measure == "P-forecast:" + fc.model_id
    kw = {"sigma2_0": 1e-4} if isinstance(model, V.EWMAModel) else {}
    sim = model.simulate(fit.params, 20, seed=1, **kw)
    assert isinstance(sim, V.SimulatedGarch) and sim.measure == "P"
    if isinstance(model, V.GarchModel):
        nic = model.news_impact(fit.params, np.array([-0.01, 0.0, 0.01]))
        assert np.shape(nic) == (3,) and np.all(np.isfinite(nic))


# --------------------------------------------------------------------------------------------- #
# Appendix A goldens, re-asserted from _p6_oracle
# --------------------------------------------------------------------------------------------- #
def test_golden_g_ols_and_wald():
    d = OE.fixture_ols()
    y, X, g = d["y"], d["X"], d["groups"]
    for cov, kw in (("classical", {}), ("HC0", {}), ("HC1", {}), ("HAC", {"lags": 2}),
                    ("cluster", {"groups": g})):
        lib = E.ols(y, X, cov=cov, **kw)
        ora = OE.ols_matrix(y, X, cov=cov, **kw)
        assert_close(lib.params, ora["params"], rtol=1e-12, atol=0.0, label=cov)
        assert_close(lib.bse, ora["bse"], rtol=1e-10, atol=0.0, label=cov)
    assert_close(E.ols(y, X).r2, OE.ols_matrix(y, X)["r2"], rtol=1e-12, atol=0.0)
    R_ = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    r_ = np.array([0.5, -0.3])
    lib = E.wald_test(E.ols(y, X), R_, r_)
    ora = OE.wald(OE.ols_matrix(y, X)["params"], OE.ols_matrix(y, X)["cov"], R_, r_)
    assert_close(lib.statistic, ora["statistic"], rtol=1e-10, atol=0.0)
    assert_close(lib.pvalue, ora["pvalue"], rtol=1e-9, atol=1e-300)


def test_golden_g_nwlags_cov_psd():
    for n in OE.GOLDENS["G-NWLAGS"].setup["n"]:
        for rule in ("nw1994", "sw", "schwert"):
            assert E.nw_lags(n, rule) == OE.nw_lags(n, rule), (n, rule)
    P = OE.fixture_cov_panel()
    assert_close(E.sample_cov(P), OE.sample_cov(P), rtol=1e-12, atol=0.0)
    assert_close(E.ewma_cov(P).cov[-1] if np.ndim(E.ewma_cov(P).cov) == 3 else E.ewma_cov(P).cov,
                 OE.ewma_cov(P)[-1] if np.ndim(OE.ewma_cov(P)) == 3 else OE.ewma_cov(P),
                 rtol=1e-12, atol=0.0)
    assert_close(E.long_run_cov(P, 3).value, OE.long_run_cov(P, 3), rtol=1e-12, atol=0.0)
    A = OE.fixture_psd()
    assert_close(E.psd_repair(A).matrix, OE.psd_clip(A)["matrix"], rtol=0.0, atol=1e-14)


def test_golden_g_adf_eg_mackinnon_statarb():
    x = OE.fixture_adf()
    for reg in ("n", "c", "ct"):
        for lags in (0, 2):
            lib = E.adf(x, regression=reg, lags=lags)
            ora = OE.adf(x, regression=reg, lags=lags)
            assert_close(lib.statistic, ora["stat"], rtol=1e-12, atol=0.0, label=(reg, lags))
            assert_close(lib.pvalue, ora["pvalue"], rtol=1e-9, atol=1e-15, label=(reg, lags))
            assert lib.nobs == ora["nobs"]
            for k, v in ora["crit"].items():
                assert_close(lib.critical_values[k], v, rtol=1e-12, atol=0.0)
    z, y = OE.fixture_eg()
    for lags in (0, 1):
        lib = E.engle_granger(y, z, lags=lags)
        ora = OE.engle_granger(y, z, lags=lags)
        assert_close(lib.statistic, ora["stat"], rtol=1e-12, atol=0.0)
        assert_close(lib.pvalue, ora["pvalue"], rtol=1e-9, atol=1e-15)
    for reg, nv in (("c", 1), ("ct", 1), ("c", 2)):
        for k, v in OE.mackinnon_crit(regression=reg, n_vars=nv, nobs=250).items():
            assert_close(E.mackinnon_crit(regression=reg, n_vars=nv, nobs=250)[k], v, rtol=1e-12,
                         atol=0.0)
        for s in (-4.0, -2.5, -1.0):
            assert_close(E.mackinnon_pvalue(s, regression=reg, n_vars=nv),
                         OE.mackinnon_pvalue(s, regression=reg, n_vars=nv), rtol=1e-9, atol=1e-15)
    # statarb pin: the delegated _engle_granger equals the oracle's no-constant ADF
    from dlab.statarb.hedge_ratios import _engle_granger
    ar1 = OE.fixture_statarb_ar1()
    for lags in (1, 3):
        assert_close(_engle_granger(ar1, lags=lags)["adf_stat"],
                     OE.adf(ar1, regression="n", lags=lags)["stat"], rtol=1e-12, atol=0.0)


def test_golden_g_kpss_lb_archlm_yw():
    x = OE.fixture_kpss()
    for lags in (0, 2, 4, "auto"):
        lib, ora = E.kpss(x, lags=lags), OE.kpss(x, lags=lags)
        assert_close(lib.statistic, ora["stat"], rtol=1e-12, atol=0.0, label=lags)
        assert_close(lib.pvalue, ora["pvalue"], rtol=1e-12, atol=0.0, label=lags)
    lb = OE.fixture_lb()
    for h in (1, 5, 10):
        lib, ora = E.ljung_box(lb, lags=h), OE.ljung_box(lb, h)
        assert_close(lib.statistic, ora["Q"], rtol=1e-12, atol=0.0)
        assert_close(lib.pvalue, ora["pvalue"], rtol=1e-9, atol=1e-300)
        assert_close(E.ljung_box(lb, lags=h, boxpierce=True).statistic, ora["BP"], rtol=1e-12,
                     atol=0.0)
    e = OE.fixture_archlm()
    for q in (1, 4):
        assert_close(E.arch_lm(e, nlags=q).statistic, OE.arch_lm(e, q)["LM"], rtol=1e-11, atol=0.0)
    yw = OE.fixture_yw()
    for p in (1, 2, 3):
        lib, ora = E.yule_walker(yw, p), OE.yule_walker(yw, p)
        assert_close(lib.phi, ora["phi"], rtol=1e-12, atol=1e-15)
        assert_close(lib.sigma2, ora["sigma2"], rtol=1e-12, atol=0.0)


def test_golden_laws_and_law_pricer():
    """Normal ≡ BS, mixture ≡ Merton (GV-11), Laplace closed form (GV-06), truncated t (two methods),
    law moments (M9, GV-07)."""
    S, T, r, q, s = 100.0, 0.5, 0.03, 0.01, 0.2
    for K in (80.0, 110.0, 130.0):
        assert_close(Di.law_price(S, K, T, r, s, q, law=Di.Normal()).price,
                     OD.bs(S, K, T, r, s, q, "call"), rtol=0.0, atol=1e-12 * max(S, K))
        assert_close(Di.law_price(S, K, T, r, s, q, law=Di.Laplace()).price,
                     OD.laplace_price(S, K, T, r, s, q), rtol=1e-11, atol=1e-13)
    mix = Di.PoissonNormalMixture.from_merton(lam=1.0, mu_j=-0.05, delta=0.1, sigma_d=0.2, T=T)
    sig_tot = mix.sigma_total
    assert_close(Di.law_price(S, 110.0, T, r, sig_tot, q, law=mix).price,
                 OD.merton_price(S, 110.0, T, r, 0.2, q, lam=1.0, mu_j=-0.05, delta=0.1),
                 rtol=1e-10, atol=1e-12)
    P = OD.trunc_t_gl_setup(4.0)
    for K in (80.0, 100.0, 120.0):
        assert_close(Di.law_price(S, K, T, r, s, q, law=Di.TruncatedStudentT(nu=4.0)).price,
                     OD.trunc_t_gl_price(P, S, K, T, r, s, q), rtol=0.0, atol=1e-10)
    for nu in (3.0, 5.0, 8.0):
        assert_close(Di.StudentT(nu=nu).mean_abs(), OD.std_t_eabs(nu), rtol=1e-13, atol=0.0)
    lm = OD.laplace_moments()
    assert_close(Di.Laplace().mean_abs(), lm["eabs"], rtol=1e-14, atol=0.0)
    for law in (Di.Normal(), Di.Laplace(), Di.StudentT(nu=6.0)):
        assert_close(law.second_moment_negative(), 0.5, rtol=1e-12, atol=0.0)   # κ⁻ (GV-07)


def test_golden_garch_recursions_forecasts_nic_ewma():
    g = OG.GOLDENS["G-REC"].setup
    eps = np.asarray(g["eps"])
    gp = dict(g["garch"])
    bc = OG.backcast(eps)
    lib = G.filter_variance(eps, V.GarchSpec(), gp)
    ora = OG.garch_loop(eps, gp["omega"], (gp["alpha[1]"],), (), (gp["beta[1]"],), bc=bc,
                        include_next=True)
    assert_close(lib.sigma2, ora[:-1], rtol=1e-13, atol=0.0)
    assert_close(lib.sigma2_next, ora[-1], rtol=1e-13, atol=0.0)
    assert_close(lib.loglik, OG.loglik(eps, gp), rtol=1e-13, atol=0.0)
    gj = dict(g["gjr"])
    lib = G.filter_variance(eps, V.GarchSpec(o=1), gj)
    ora = OG.garch_loop(eps, gj["omega"], (gj["alpha[1]"],), (gj["gamma[1]"],), (gj["beta[1]"],),
                        bc=bc)
    assert_close(lib.sigma2, ora[:len(eps)], rtol=1e-13, atol=0.0)
    ew = V.ewma_variance(eps)
    assert_close(ew.sigma2, OG.ewma_loop(eps, 0.94, bc=bc)[:len(eps)], rtol=1e-13, atol=0.0)
    # closed-form forecasts (G-UNC, G-FC)
    P_ = gp["alpha[1]"] + gp["beta[1]"]
    fc = G.forecast_with_params(eps, V.GarchSpec(), gp, 252)
    s2n = G.filter_variance(eps, V.GarchSpec(), gp).sigma2_next
    assert_close(fc.variance, OG.forecast_closed(s2n, gp["omega"], P_, 252), rtol=1e-12, atol=0.0)
    assert_close(fc.total_variance, OG.total_variance_closed(s2n, gp["omega"], P_, 252),
                 rtol=1e-12, atol=0.0)
    # NIC (G-NIC)
    n = OG.GOLDENS["G-NIC"].setup
    e = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    nj = dict(n["gjr"])
    sigma_bar = nj["omega"] / (1 - nj["alpha[1]"] - nj["gamma[1]"] / 2 - nj["beta[1]"])
    assert_close(G.news_impact(V.GarchSpec(o=1), nj, e),
                 OG.news_impact(e, nj["omega"], nj["alpha[1]"], nj["gamma[1]"], nj["beta[1]"],
                                sigma2_prev=sigma_bar), rtol=1e-13, atol=0.0)
    # EWMA weights (G-EWMA)
    for nn in OG.GOLDENS["G-EWMA"].setup["n"]:
        assert_close(VE.ewma_weights(0.94, np.arange(1, nn + 1)), OG.ewma_weights(0.94, nn),
                     rtol=1e-14, atol=0.0)


def test_golden_losses_mz_dm():
    q = OEV.GOLDENS["G-QLIKE"].setup
    px, f1 = np.asarray(q["proxy"]), np.asarray(q["f1"])
    assert_close(V.qlike(px, f1), OEV.qlike(px, f1), rtol=1e-13, atol=0.0)
    assert_close(V.qlike(px, f1, form="normalized"), OEV.qlike(px, f1, form="normalized"),
                 rtol=1e-12, atol=1e-18)
    assert_close(V.mse(px, f1), OEV.mse(px, f1), rtol=1e-13, atol=0.0)
    m = OEV.GOLDENS["G-MZ"].setup
    for form in ("ols", "gls"):
        for lags in (0, 2):
            lib = V.mincer_zarnowitz(np.asarray(m["proxy"]), np.asarray(m["forecast"]), form=form,
                                     lags=lags)
            ora = OEV.mincer_zarnowitz(m["proxy"], m["forecast"], form=form, lags=lags)
            assert_close(lib.a, ora["a"], rtol=1e-10, atol=1e-16, label=(form, lags))
            assert_close(lib.b, ora["b"], rtol=1e-10, atol=0.0, label=(form, lags))
            assert_close(lib.wald, ora["wald"], rtol=1e-9, atol=0.0, label=(form, lags))
    t = np.arange(1, 13, dtype=float)
    L1 = 1 + 0.3 * np.sin(1.7 * t) + 0.05 * t
    L2 = 1 + 0.25 * np.cos(1.1 * t)
    for h in (1, 2, 3):
        for kernel in ("uniform", "bartlett"):
            lib = V.diebold_mariano(L1, L2, h=h, kernel=kernel)
            ora = OEV.diebold_mariano(L1, L2, h=h, kernel=kernel)
            assert_close(lib.stat_hln, ora["stat_hln"], rtol=1e-12, atol=0.0, label=(h, kernel))
            assert_close(lib.pvalue, ora["pvalue"], rtol=1e-10, atol=0.0, label=(h, kernel))


@pytest.mark.parametrize("case", ["n21_thanksgiving", "n22", "fri_mon"])
def test_golden_bridge_and_vrp_arithmetic(case):
    """G-BRIDGE / G-VRP (GV-15, GV-23, HP-21): the session count n, TV = n v, σ_BS = √(TV / T) and the
    matched-total ATM call; VRP = MFIV − TV / τ on the same τ."""
    start, end, hol = OEV.GOLDENS["G-BRIDGE"].setup["cases"][case]
    ref = OEV.bridge_case(case)
    v = 0.18 ** 2 / 252
    prov = V.ConstantVarianceProvider(var_per_session=v)
    tv, n, info = V.expected_total_variance(prov, start, end, holidays=hol, return_info=True)
    assert n == ref["n"] and info["gap_sessions"] == 0
    assert_close(tv, ref["TV"], rtol=1e-13, atol=0.0)
    fr = prov.forecast(start, ref["n"])
    res = V.forecast_value(100.0, 100.0, ref["T"], 0.04, fr, 0.01, asof=start, expiry=end,
                           holidays=hol)
    assert isinstance(res, PricingResult)
    assert_close(res.price, ref["call_matched"], rtol=1e-12, atol=0.0)
    assert_close(res.diagnostics["sigma_bs"], ref["sigma_bs"], rtol=1e-13, atol=0.0)
    vr = OEV.vrp(0.04, ref["TV"], ref["T"], n=ref["n"])
    assert_close(vr["vrp"], ref["vrp_vrp"], rtol=1e-12, atol=1e-16)


def test_golden_roughvol_closed_forms():
    qg = OR.GOLDENS["G01"].setup["q"]
    assert_close(RSC.K_q(np.asarray(qg)), OR.K_q(np.asarray(qg)), rtol=1e-13, atol=0.0)
    k = np.arange(6)
    assert_close(R.fgn_autocov(k, 0.14), OR.fgn_autocov(k, 0.14), rtol=1e-13, atol=1e-16)
    Hs = np.asarray(OR.GOLDENS["G11"].setup["H"])
    assert_close(R.c_H(Hs), OR.c_H(Hs), rtol=1e-11, atol=0.0)
    for H in (0.14, 0.10):
        for d in (1, 5, 20):
            assert_close(R.kernel_weights(H, d).weights, OR.kernel_weights(H, d)["weights"],
                         rtol=1e-11, atol=1e-300, label=(H, d))
    th = np.asarray(OR.GOLDENS["G20"].setup["theta"])
    assert_close(R.f_theta(th, 0.14), OR.f_theta(th, 0.14), rtol=1e-11, atol=0.0)
    lags = np.array([1.0, 5.0, 20.0, 100.0])
    assert_close(R.fou_autocov(lags, H=0.53, nu=0.3, alpha=0.5),
                 np.array([OR.fou_autocov_closed_form(x, 0.53, 0.3, 0.5) for x in lags]),
                 rtol=1e-9, atol=1e-12)
    assert_close(R.m2_model(lags, H=0.53, nu=0.3, alpha=0.5),
                 np.array([OR.fou_m2(x, 0.53, 0.3, 0.5) for x in lags]), rtol=1e-9, atol=1e-12)
    t1 = R.table_c1()
    ora = OR.table_c1()
    for w in (0.0, 1 / 24, 1 / 3):
        row = t1.row(w)
        for f in ("H_hat", "alpha_hat"):
            assert_close(row[f], ora[w][f], rtol=1e-11, atol=1e-14, label=(w, f))
    rho = OR.acf_biased(_X, 10)[1:]
    assert_close(RL.bartlett_se(rho, len(_X)), OR.bartlett_se(rho, len(_X)), rtol=1e-13, atol=0.0)
    assert_close(RL.fracdiff_weights(0.4, 50), OR.fracdiff_weights(0.4, 50), rtol=1e-13, atol=0.0)


def test_golden_greeks_shadow_trailing_beta_and_ladder():
    assert_close(SF.tau_min_years(1.0), OGL.tau_min_years(1.0), rtol=1e-15, atol=0.0)
    s = OGL.GOLDENS["G8"].setup
    pr = bsm.price(s["S"], s["K"], s["T"], s["r"], s["sigma"], s["q"], greeks=True, order=2).greeks
    og = OGL.bs_greeks(s["S"], s["K"], s["T"], s["r"], s["sigma"], s["q"])
    for beta in s["betas"]:
        lib = SH.shadow_greeks(pr, spot=s["S"], beta=beta)
        ora = OGL.shadow_greeks(og["delta"], og["gamma"], og["vega"], og["vanna"], og["volga"],
                                spot=s["S"], beta=beta)
        assert_close(lib.delta_shadow, ora["delta_shadow"], rtol=1e-12, atol=1e-15, label=beta)
        assert_close(lib.gamma_shadow, ora["gamma_shadow"], rtol=1e-12, atol=1e-15, label=beta)
    g10 = OGL.GOLDENS["G10"].setup
    spot, iv = OGL.synthetic_spot_iv(g10["n_returns"], g10["beta"], seed=g10["seed"])
    lib = SH.trailing_spot_vol_beta(spot, iv, window=g10["window"])
    ora = OGL.trailing_spot_vol_beta(spot, iv, window=g10["window"])
    assert np.array_equal(np.isnan(lib.beta), np.isnan(ora["beta"]))
    fin = np.isfinite(ora["beta"])
    assert_close(lib.beta[fin], ora["beta"][fin], rtol=1e-11, atol=1e-14)
    # the quote ladder: nodes reproduced, Fritsch-Butland PCHIP between nodes, parity puts
    K, C = OGL.ladder_nodes(0.70, 1.50, 0.05)
    lad = QuoteLadder(strikes=K, calls=C, **_LAD)
    assert_close(lad.call(K), C, rtol=1e-14, atol=1e-12)
    k = np.linspace(K[0], K[-1], 97)
    assert_close(lad.call(k), PchipInterpolator(K, C)(k), rtol=1e-12, atol=1e-10)
    S0, r, q, T = _LAD["spot"], _LAD["r"], _LAD["q"], _LAD["T"]
    assert_close(lad.put(k), lad.call(k) - S0 * math.exp(-q * T) + k * math.exp(-r * T),
                 rtol=1e-12, atol=1e-9)


# --------------------------------------------------------------------------------------------- #
# point in time: future perturbation and append (§0.5 rule (6))
# --------------------------------------------------------------------------------------------- #
def _rows_upto(origins, arr, t0):
    origins = np.asarray(origins)
    keep = origins <= t0
    assert keep.any(), "no origin <= t0: the check would be vacuous"
    return np.asarray(arr)[keep]


def _forecast_arrays(rf) -> dict[str, np.ndarray]:
    v = rf.variance
    if isinstance(v, Mapping):
        return {k: np.asarray(a) for k, a in v.items()}
    return {"_": np.asarray(v)}


N_PIT, T0_PIT = 560, 420


@pytest.fixture(scope="module")
def ret_data():
    r = _garch_returns(N_PIT + 60, 11)
    return r[:N_PIT], r, _days(N_PIT + 60)


def _rs(values, dates):
    return ReturnSeries(dates[:len(values)], values)


def _check_rolling(fcs_factory, *, returns=None, rv=None, kind="returns", t0=T0_PIT, **kw):
    """Run ``rolling_origin`` on base / perturbed / appended inputs (fresh forecasters each run)."""
    base, full, dates = returns if kind == "returns" else rv
    mk = (lambda v: _rs(v, dates)) if kind == "returns" else (
        lambda v: RVSeries(dates[:len(v)], v, "synthetic"))
    run = (lambda s: V.rolling_origin(fcs_factory(), returns=s, **kw)) if kind == "returns" else (
        lambda s: V.rolling_origin(fcs_factory(), rv=s, **kw))
    a = run(mk(base))
    pert = np.array(base)
    pert[t0 + 1:] = pert[t0 + 1:] * (1.7 if kind == "returns" else 2.3)
    b = run(mk(pert))
    c = run(mk(full))
    fa, fb, fc = _forecast_arrays(a), _forecast_arrays(b), _forecast_arrays(c)
    assert fa.keys() == fb.keys() == fc.keys()
    for k in fa:
        _same(_rows_upto(b.origins, fb[k], t0), _rows_upto(a.origins, fa[k], t0),
              label=("perturbation", k))
        n_a = len(a.origins)
        assert_close(np.asarray(c.origins)[:n_a], np.asarray(a.origins), **EXACT)
        _same(fc[k][:n_a], fa[k], label=("append", k))
    return a


def test_pit_evaluator_with_garch_ewma_and_param_forecasters(ret_data):
    fcs = lambda: [V.GarchForecaster(), V.EWMAForecaster(),                      # noqa: E731
                   V.ParamForecaster(V.GarchSpec(), GP, forecaster_id="true")]
    a = _check_rolling(fcs, returns=ret_data, horizon=3, window=300, refit_every=60, step=1)
    assert a.point_in_time is True and a.lookahead is None
    # the evaluator proper: forecasts with origin <= t0 unchanged by perturbation and append
    base, full, dates = ret_data
    pert = np.array(base)
    pert[T0_PIT + 1:] *= 1.7
    kw = dict(horizons=(1, 3), window=300, refit_every=60, proxy="squared_returns")
    ea = V.evaluate(fcs(), returns=_rs(base, dates), **kw)
    eb = V.evaluate(fcs(), returns=_rs(pert, dates), **kw)
    ec = V.evaluate(fcs(), returns=_rs(full, dates), **kw)
    assert len(ea.forecast_tv) == 3
    for model, by_h in ea.forecast_tv.items():
        for h, arr in by_h.items():
            n_a = len(arr)
            _same(_rows_upto(eb.origins, eb.forecast_tv[model][h], T0_PIT),
                  _rows_upto(ea.origins, arr, T0_PIT), label=(model, h))
            _same(ec.forecast_tv[model][h][:n_a], arr, label=(model, h, "append"))
    assert ea.point_in_time is True


def test_pit_ar_har_and_rfsv_forecasters_through_the_engine():
    n, extra = 820, 60
    full = _rv(n + extra, 21)
    dates = _days(n + extra)
    data = (full[:n], full, dates)
    fcs = lambda: [R.ARForecaster(5, window=300), R.HARForecaster(window=300),    # noqa: E731
                   R.RFSVForecaster(hurst_window=400, min_hurst_obs=300, refresh_every=50)]
    a = _check_rolling(fcs, rv=data, kind="rv", t0=700, horizon=2, window=500, refit_every=40,
                       step=1)
    assert a.point_in_time is True
    rf = _forecast_arrays(a)
    assert any(np.isfinite(v).any() for v in rf.values())


def test_pit_model_provider_and_vrp(ret_data):
    base, full, dates = ret_data
    pert = np.array(base)
    pert[T0_PIT + 1:] *= 1.7

    def prov(v):
        return V.ModelProvider(V.EWMAForecaster(), returns=_rs(v, dates), window=300, refit_every=50)

    pa, pb, pc = prov(base), prov(pert), prov(full)
    for t in (310, 350, T0_PIT):
        asof = dates[t]
        fa = pa.forecast(asof, 5)
        assert_close(pb.forecast(asof, 5).variance, fa.variance, **EXACT)
        assert_close(pc.forecast(asof, 5).variance, fa.variance, **EXACT)
    # VRP and vrp_rows through the provider: asof <= t0 unchanged
    asof = dates[T0_PIT]
    K = np.arange(50.0, 200.0, 1.0)
    stamp = np.datetime64(str(asof) + "T21:00")
    snap = synthetic.bs_chain(100.0, 0.04, 0.01, 0.2, [30 / 365], K, rel_spread=0.0, asof=stamp)
    term = M.mfiv_term_structure(snap)
    expiry = str(asof + np.timedelta64(30, "D"))
    va = V.vrp_term_structure(term, pa, asof=asof, expiries=[expiry], mfiv_asof=stamp)
    for p in (pb, pc):
        vb = V.vrp_term_structure(term, p, asof=asof, expiries=[expiry], mfiv_asof=stamp)
        assert_close(vb.vrp, va.vrp, **EXACT)
        assert_close(vb.forecast_total, va.forecast_total, **EXACT)
    asofs = [dates[T0_PIT - 5], dates[T0_PIT]]
    stamps = [np.datetime64(str(d) + "T21:00") for d in asofs]
    terms = [M.mfiv_term_structure(synthetic.bs_chain(100.0, 0.04, 0.01, 0.2, [30 / 365], K,
                                                      rel_spread=0.0, asof=s)) for s in stamps]
    exps = [[str(d + np.timedelta64(30, "D"))] for d in asofs]
    ra = V.vrp_rows(asofs, terms, pa, expiries_by_asof=exps, mfiv_asof_by_asof=stamps)
    for p in (pb, pc):
        rb = V.vrp_rows(asofs, terms, p, expiries_by_asof=exps, mfiv_asof_by_asof=stamps)
        assert_close(rb.vrp, ra.vrp, **EXACT)


def test_pit_rfsv_provider_trailing_h():
    n, extra, t0 = 820, 60, 700
    full = _rv(n + extra, 23)
    dates = _days(n + extra)
    base = full[:n]
    pert = np.array(base)
    pert[t0 + 1:] *= 2.3
    kw = dict(hurst_window=400, min_hurst_obs=300, refresh_every=50)

    def prov(v):
        return R.RFSVProvider(RVSeries(dates[:len(v)], v, "synthetic"), **kw)

    pa, pb, pc = prov(base), prov(pert), prov(full)
    for t in (650, t0):
        fa = pa.forecast(dates[t], 3)
        assert np.all(np.isfinite(fa.variance)), fa.diagnostics
        assert_close(pb.forecast(dates[t], 3).variance, fa.variance, **EXACT)
        assert_close(pc.forecast(dates[t], 3).variance, fa.variance, **EXACT)


def test_pit_trailing_spot_vol_beta_and_rolling_ols():
    spot, iv = OGL.synthetic_spot_iv(400, -0.8, seed=12345)
    t0 = 300
    a = SH.trailing_spot_vol_beta(spot, iv, window=60)
    sp2, iv2 = np.array(spot), np.array(iv)
    sp2[t0 + 2:] *= 1.3                                       # beta[t] uses returns <= t (spot <= t + 1)
    iv2[t0 + 2:] += 0.05
    b = SH.trailing_spot_vol_beta(sp2, iv2, window=60)
    ext_s, ext_iv = OGL.synthetic_spot_iv(100, -0.8, seed=999)
    spa = np.r_[spot, spot[-1] * ext_s[1:] / ext_s[0]]          # the sample extended by 100 pairs
    iva = np.r_[iv, iv[-1] + (ext_iv[1:] - ext_iv[0])]
    c = SH.trailing_spot_vol_beta(spa, iva, window=60)
    _same(b.beta[:t0 + 1], a.beta[:t0 + 1], label="beta perturbation")
    _same(c.beta[:len(a.beta)], a.beta, label="beta append")
    assert np.isfinite(a.beta[:t0 + 1]).sum() > 100
    y = np.r_[_Y, _RNG.standard_normal(50)]
    x = np.r_[_X, _RNG.standard_normal(50)]
    ra = E.rolling_ols(_Y, _X, window=50)
    y2 = np.array(_Y)
    y2[201:] *= 5.0
    rb = E.rolling_ols(y2, _X, window=50)
    rc = E.rolling_ols(y, x, window=50)
    for f in ("alpha", "beta", "se_beta"):
        _same(np.asarray(getattr(rb, f))[:201], np.asarray(getattr(ra, f))[:201], label=f)
        _same(np.asarray(getattr(rc, f))[:300], np.asarray(getattr(ra, f)), label=f)


# --------------------------------------------------------------------------------------------- #
# VF7 and VF12
# --------------------------------------------------------------------------------------------- #
def test_vf7_full_sample_provenance_is_not_point_in_time():
    n = 700
    rv = _rv(n, 31)
    rvs = RVSeries(_days(n), rv, "synthetic")
    common = dict(rv=rvs, proxy="rv", horizons=(1,), window=500, step=20)
    ok = V.evaluate([R.RFSVForecaster(H=0.14, nu=0.3, params_provenance="given_ex_ante")], **common)
    assert ok.point_in_time is True and ok.lookahead is None
    fs = V.evaluate([R.RFSVForecaster(H=0.14, nu=0.3, params_provenance="full_sample")], **common)
    assert fs.lookahead is None
    assert fs.point_in_time is False


def test_vf12_session_rule_on_a_2100z_stamped_series():
    n = 400
    days = _days(n, "2025-03-03")
    stamps = np.array([np.datetime64(str(d) + "T21:00") for d in days])
    r = _garch_returns(n, 41)
    sessions = V.session_dates(stamps, "dates")
    assert_close(sessions.astype("datetime64[D]").astype(np.int64), days.astype(np.int64), **EXACT)
    assert V.session_date(stamps[5], allow_instant=True) == days[5]
    with pytest.raises(ValueError, match="asof"):
        V.session_date(stamps[5])                                    # an instant needs allow_instant
    p_stamp = V.ModelProvider(V.EWMAForecaster(), returns=ReturnSeries(stamps, r), window=300)
    p_day = V.ModelProvider(V.EWMAForecaster(), returns=ReturnSeries(days, r), window=300)
    t = 350
    fa = p_stamp.forecast(str(days[t]), 4)
    fb = p_day.forecast(days[t], 4)
    assert_close(fa.variance, fb.variance, **EXACT)
    # a weekend asof uses the Friday close as a stale origin (VF12; no look-ahead past it)
    sat_idx = next(i for i in range(300, n - 1) if (days[i + 1] - days[i]).astype(int) == 3)
    sat = days[sat_idx] + np.timedelta64(1, "D")
    fs = p_stamp.forecast(str(sat), 4)
    assert_close(fs.variance, p_stamp.forecast(str(days[sat_idx]), 4).variance, **EXACT)
    # (asof Saturday, expiry Tuesday]: n = 2 sessions (Mon, Tue), origin Friday, gap 0 sessions
    tv, n_s, info = V.expected_total_variance(p_stamp, str(sat), str(days[sat_idx + 2]),
                                              return_info=True)
    assert n_s == 2 and info["gap_sessions"] == 0, info
    assert info["origin"] == days[sat_idx], info
    assert_close(tv, float(np.sum(fs.variance[:2])), rtol=1e-14, atol=0.0)
    with pytest.raises(ValueError, match="asof"):
        p_stamp.forecast(str(stamps[t]), 4)                          # an intraday asof raises
