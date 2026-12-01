"""Phase 7 exit criteria, end to end (lead integration acceptance test, gate G10).

Written from the Phase 7 interface contract text (§0.1, §0.2, §0.5, §11, Appendix A), not from the builders'
tests. It checks, through the public package exports:

* **R1** for the kernels of the §0.5 R1 scope: all-0-d input gives Python floats (``lee_slope_ok`` a bool); a
  (1,) input stays (1,); an (n,) input gives (n,); NaN propagates cell by cell;
* **D-inf** (§0.2, "No new named exemption in P7"): ±inf in a numeric input raises ValueError naming the
  argument, for the new public functions of every Phase 7 module; contract terms (parameter objects,
  configuration) also refuse NaN; bools are refused where a number is required. The one contract-defined
  routing is BX4: a non-finite ``BoxQuote.package_price`` is accepted by the value type and mapped to the QC
  flag ``invalid_price`` by ``box_rate_points`` before the kernels (which themselves raise);
* **D-measure** at the new pricing seams and **R3**: ``seed=None`` records the drawn entropy and
  ``seed=<recorded>`` replays bit for bit, for every seeded function (LHS, the multistart, ``model_chain``,
  Heston paths and MC estimators, the hedge control variates and the SE ladder); a Generator is recorded as
  "generator";
* the **unchanged signatures** (inspect) of ``heston.price``, ``heston.price_mc``, ``monte_carlo.price``,
  ``paths.simulate_paths``, ``paths.path_expectation``, ``vol.implied_vol``, ``varswaps.mtm.mark_variance_swap``
  and ``structures.roll.solve_plug`` (pinned as they were on the Phase 6 close-out commit);
* the **Appendix A goldens**, re-asserted from ``_p7_oracle`` (stored oracle values, re-derived on both venvs by
  the ``infra/test_p7_oracle_*`` self-tests, or oracle functions called here), never from the builders' tests;
  the Monte Carlo rows (SF-G3, CH-G2, FT-G3/G4, HE-G9 MC, HE-G10, HE-G11, SB-G16, CV-G1/G2, VC-G7) are asserted
  within Bonferroni / SE bands by the builders' slow tests and are represented here by one reduced CV-G3 floor;
* the **point-in-time** checks: CH10 (a warm start dated after the quotes raises; one dated at the quotes'
  asof is accepted), RC2 (a fit dated after its market state raises, even with ``allow_stale_params``), BX4
  (box quotes stamped after ``asof`` are ignored and counted, and perturbing them leaves every output
  unchanged);
* the **measure rule for parameters**: every P7 function taking Heston ``params`` except ``simulate_paths``
  refuses a ``"P"``-labelled ``HestonParams`` naming params;
* the **CH3 "every keyword explicit"** rule: an AST check of the ``least_squares`` call in
  ``calibration/least_squares.py``.

Sources: Phase 7 interface contract §0.1 (R1, R3), §0.2 (D-inf, D-measure), §0.3 CH3, CH10, RC2, BX4, HE2,
§0.5 (R1 scope, PIT rules), §0.6, §11 ("tests/infra/test_p7_contract.py"), Appendix A; ERRATA HP-03, HP-10,
HP-14, HP-29, HP-30, MS-02, MS-04, MS-05, MS-09, MS-35, MS-36, MS-38, VS-08, VS-24, GV-30.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import pathlib
import warnings

import numpy as np
import pytest

from dlab import calibration as C
from dlab import rates as Rt
from dlab import varswaps as VS
from dlab.attribution import recalibration as RC
from dlab.core.curves import DiscountCurve
from dlab.core.result import PricingResult
from dlab.data import synthetic
from dlab.models import heston as H
from dlab.models import monte_carlo as MC
from dlab.models import paths as P
from dlab.structures import roll
from dlab.structures.marks import CalibratedSurfaceAdapter
from dlab.tests._helpers import assert_close, bonferroni_z
from dlab.tests._p7_oracle import calib as OC
from dlab.tests._p7_oracle import heston as OH
from dlab.tests._p7_oracle import mc as OM
from dlab.tests._p7_oracle import rates as ORt
from dlab.tests._p7_oracle import sabr as OS
from dlab.tests._p7_oracle import surface as OSF
from dlab.tests._p7_oracle import varswap as OV
from dlab.varswaps import mtm
from dlab.vol import implied_vol
from dlab.vol import sabr as SB
from dlab.vol import surface as SF

PKG_ROOT = pathlib.Path(C.__file__).resolve().parents[1]
ASOF = np.datetime64("2026-11-20T21:00:00", "us")
A0 = np.datetime64("2026-01-02T21:00:00", "us")
ONE_DAY = np.timedelta64(1, "D")
HP = H.HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
HK = {"kappa": 2.0, "theta": 0.04, "xi": 0.5, "v0": 0.04}
F_S = 0.05


def _hp(values) -> H.HestonParams:
    return H.HestonParams(**dict(zip(OH.PARAM_NAMES, values)))


def _box_quote(price, *, side="mid", days=91, stamp=ASOF, k1=100.0, k2=125.0):
    return Rt.BoxQuote(k1=k1, k2=k2, side=side, package_price=price, source="complex_order_book", firmness="firm",
                       timestamp=stamp, premium_settlement=stamp, payoff_settlement=stamp + np.timedelta64(days, "D"))


# --------------------------------------------------------------------------------------------- #
# shared fixtures (small, deterministic)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def market():
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        snap = synthetic.bs_chain(100.0, 0.03, 0.01, lambda K_, t: 0.2 - 0.1 * np.log(K_ / 100.0),
                                  [0.25, 0.5, 1.0], np.linspace(70.0, 130.0, 25), asof=ASOF)
        out["snap"] = snap
        out["surface"] = SF.build_surface(snap)
        out["surface_flat"] = SF.build_surface(snap, extrapolation="flat")
        out["quotes"] = C.QuoteSet.from_surface(out["surface"])
        out["merton"] = C.fit_merton(out["quotes"], n_starts=1, seed=1)
        design = OC.QuoteDesign(np.repeat([0.5, 1.0], 9), np.tile(np.linspace(80.0, 120.0, 9), 2), S=100.0,
                                r=0.03, q=0.01)
        iv = np.asarray(OC.heston_quotes(tuple(HP.as_kwargs().values()), design).iv, float)
        hq = C.QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                                    right=np.where(design.call, "call", "put"), iv=iv, S=design.S, asof=ASOF,
                                    snapshot_id="oracle:p7_contract")
        out["heston_quotes"] = hq
        out["heston_design_iv"] = (design, iv)
        out["heston"] = C.fit_heston(hq, x0=HP.as_kwargs(), n_starts=0)
        out["heston_slice"] = C.fit_heston(hq, scope="per_slice", from_joint=out["heston"], n_starts=0)
        Ks = F_S * np.exp(np.linspace(-0.4, 0.4, 9))
        ivs = SB.hagan_vol(Ks, F_S, 1.0, 0.03, 0.5, -0.3, 0.4)
        sq = C.QuoteSet.from_arrays(tau=np.full(9, 1.0), K=Ks, F=np.full(9, F_S), DF=np.full(9, 0.97),
                                    right="call", iv=ivs, S=F_S * 0.97, asof=ASOF)
        out["sabr"] = C.fit_smile(sq, beta=0.5, n_starts=1)
    return out


# --------------------------------------------------------------------------------------------- #
# R1: kernels of the §0.5 R1 scope
# --------------------------------------------------------------------------------------------- #
def _r1_kernels(m) -> dict:
    surf, flat = m["surface"], m["surface_flat"]
    otm = flat.otm_price(0.5)
    ad = CalibratedSurfaceAdapter(surf, tau=0.5)
    ad_model = CalibratedSurfaceAdapter(m["heston"], tau=0.5)
    return {
        "durrleman_g": (lambda k: SF.durrleman_g(k, 0.04, 0.01, 0.02), 0.1),
        "lee_slope_ok": (SF.lee_slope_ok, 0.5),
        "smile_dynamics_beta": (lambda s: SF.smile_dynamics_beta(s, "sticky_moneyness"), -0.1),
        "VolSurface.iv": (lambda K: surf.iv(K, 0.5), 100.0),
        "VolSurface.total_variance": (lambda k: surf.total_variance(k, 0.5), 0.05),
        "VolSurface.forward": (surf.forward, 0.5),
        "VolSurface.discount_factor": (surf.discount_factor, 0.5),
        "OTMPrice.__call__": (otm, 100.0),
        "heston.price_grid": (lambda K: H.price_grid(100.0, K, 0.5, 0.03, 0.01, params=HP).price, 100.0),
        "sabr.hagan_vol": (lambda K: SB.hagan_vol(K, F_S, 1.0, 0.03, 0.5, -0.3, 0.4), 0.055),
        "sabr.hagan_atm_vol": (lambda F: SB.hagan_atm_vol(F, 1.0, 0.03, 0.5, -0.3, 0.4), F_S),
        "sabr.alpha_from_atm": (lambda s: SB.alpha_from_atm(s, F_S, 1.0, 0.5, -0.3, 0.4), 0.13),
        "sabr.price": (lambda K: SB.price(F_S, K, 1.0, 0.03, 0.03, 0.5, -0.3, 0.4).price, 0.055),
        "CalibrationResult.model_smile": (lambda K: m["merton"].result.model_smile(K, 0.5), 100.0),
        "SliceFits.model_smile": (lambda K: m["heston_slice"].result.model_smile(K, 0.5), 100.0),
        "HestonFit.model_smile": (lambda K: m["heston"].model_smile(K, 0.5), 100.0),
        "MertonFit.model_smile": (lambda K: m["merton"].model_smile(K, 0.5), 100.0),
        "SABRFit.model_smile": (lambda K: m["sabr"].model_smile(K, 1.0), 0.055),
        "CalibratedSurfaceAdapter.__call__": (ad, 100.0),
        "CalibratedSurfaceAdapter.__call__[model]": (ad_model, 100.0),
        "box_payoff": (lambda s: Rt.box_payoff(s, 100.0, 125.0), 110.0),
        "box_rate": (lambda b: Rt.box_rate(b, 25.0, 0.5), 24.4),
        "box_package_from_legs": (lambda c: Rt.box_package_from_legs(c, c + 0.1, 3.0, 3.1, 2.0, 2.1, 20.0,
                                                                     20.1)[2], 7.0),
        "cir_laplace": (lambda s: VS.cir_laplace(s, T=0.5, **HK), 1.0),
        "discrete_monitoring_ratio": (VS.discrete_monitoring_ratio, 21),
        "hedge_cv_price": (lambda K: P.hedge_cv_price(100.0, K, 0.5, 0.03, 0.2, 0.01, n_steps=4,
                                                      n_paths=200).price, 100.0),
    }


R1_NAMES = ("durrleman_g", "lee_slope_ok", "smile_dynamics_beta", "VolSurface.iv", "VolSurface.total_variance",
            "VolSurface.forward", "VolSurface.discount_factor", "OTMPrice.__call__", "heston.price_grid",
            "sabr.hagan_vol", "sabr.hagan_atm_vol", "sabr.alpha_from_atm", "sabr.price",
            "CalibrationResult.model_smile", "SliceFits.model_smile", "HestonFit.model_smile",
            "MertonFit.model_smile", "SABRFit.model_smile", "CalibratedSurfaceAdapter.__call__",
            "CalibratedSurfaceAdapter.__call__[model]", "box_payoff", "box_rate", "box_package_from_legs",
            "cir_laplace", "discrete_monitoring_ratio", "hedge_cv_price")
#: kernels whose input is an integer count or a bool output
_SCALAR_TYPE = {"lee_slope_ok": bool}


def test_r1_table_covers_the_contract_scope(market):
    assert set(_r1_kernels(market)) == set(R1_NAMES)


@pytest.mark.parametrize("name", R1_NAMES)
def test_r1_scalar_float_and_shape_preserving(market, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fn, x = _r1_kernels(market)[name]
        out0 = fn(x)
        assert type(out0) is _SCALAR_TYPE.get(name, float), (name, type(out0))
        dtype = int if isinstance(x, int) else float
        out1 = fn(np.array([x], dtype=dtype))
        assert isinstance(out1, np.ndarray) and out1.shape == (1,), (name, np.shape(out1))
        out3 = fn(np.array([x, x, x], dtype=dtype))
        assert isinstance(out3, np.ndarray) and out3.shape == (3,), (name, np.shape(out3))
        if name != "lee_slope_ok":
            assert_close(out3, np.full(3, float(out0)), rtol=1e-12, atol=1e-15, label=name)


@pytest.mark.parametrize("name", [n for n in R1_NAMES if n not in ("lee_slope_ok", "discrete_monitoring_ratio",
                                                                  "hedge_cv_price")])
def test_r1_kernels_propagate_nan_cell_by_cell(market, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fn, x = _r1_kernels(market)[name]
        out = np.asarray(fn(np.array([x, np.nan])), dtype=float)
        assert np.isfinite(out[0]) and np.isnan(out[1]), (name, out)


def test_r1_hedge_cv_price_marks_a_missing_strike_nan():
    res = P.hedge_cv_price(100.0, np.array([100.0, np.nan]), 0.5, 0.03, 0.2, 0.01, n_steps=4, n_paths=200)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])


# --------------------------------------------------------------------------------------------- #
# D-inf (no named exemption) and the contract-term NaN / bool rules
# --------------------------------------------------------------------------------------------- #
def _d_inf_cases(m) -> dict:
    surf = m["surface"]
    otm = m["surface_flat"].otm_price(0.5)
    ad = CalibratedSurfaceAdapter(surf, tau=0.5)
    qs = m["quotes"]
    snap = m["snap"]
    m0 = RC.MarketState(S=100.0, r=0.03, q=0.01, asof=A0)
    m1 = RC.MarketState(S=101.0, r=0.03, q=0.01, asof=A0 + ONE_DAY)
    exp = [A0 + np.timedelta64(182, "D")]

    def hparams(**kw):
        return H.HestonParams(**{**HP.as_kwargs(), **kw})

    return {
        # vol.surface
        "durrleman_g": (lambda v: SF.durrleman_g(v, 0.04, 0.0, 0.0), "k"),
        "lee_slope_ok": (SF.lee_slope_ok, "slope"),
        "smile_dynamics_beta": (lambda v: SF.smile_dynamics_beta(v, "sticky_strike"), "skew"),
        "VolSurface.iv[K]": (lambda v: surf.iv(v, 0.5), "K"),
        "VolSurface.iv[tau]": (lambda v: surf.iv(100.0, v), "tau"),
        "VolSurface.total_variance": (lambda v: surf.total_variance(v, 0.5), "k"),
        "VolSurface.forward": (surf.forward, "tau"),
        "VolSurface.discount_factor": (surf.discount_factor, "tau"),
        "OTMPrice": (otm, "K"),
        "skew_spot_vol_beta": (lambda v: SF.skew_spot_vol_beta(surf, v, rule="sticky_strike"), "tau"),
        "build_surface": (lambda v: SF.build_surface(snap, forward=v), "forward"),
        # models.heston
        "HestonParams": (lambda v: hparams(kappa=v), "kappa"),
        "price_grid[S]": (lambda v: H.price_grid(v, 100.0, 0.5, 0.03, params=HP), "S"),
        "price_grid[K]": (lambda v: H.price_grid(100.0, v, 0.5, 0.03, params=HP), "K"),
        "price_grid[T]": (lambda v: H.price_grid(100.0, 100.0, v, 0.03, params=HP), "T"),
        "price_grid[r]": (lambda v: H.price_grid(100.0, 100.0, 0.5, v, params=HP), "r"),
        "price_grid[q]": (lambda v: H.price_grid(100.0, 100.0, 0.5, 0.03, v, params=HP), "q"),
        "price_grid[v0]": (lambda v: H.price_grid(100.0, 100.0, 0.5, 0.03, params=HP, v0=v), "v0"),
        "vega_report": (lambda v: H.vega_report(100.0, v, 0.5, 0.03, params=HP), "K"),
        "simulate_paths[S0]": (lambda v: H.simulate_paths(HP, v, 0.5, 4, 10, mu=0.05, lam=0.0), "S0"),
        "simulate_paths[mu]": (lambda v: H.simulate_paths(HP, 100.0, 0.5, 4, 10, mu=v, lam=0.0), "mu"),
        "price_mc_vr": (lambda v: H.price_mc_vr(100.0, v, 0.5, 0.03, params=HP, n_paths=100, n_steps=2), "K"),
        # vol.sabr
        "SABRParams": (lambda v: SB.SABRParams(alpha=v, beta=0.5, rho=-0.3, nu=0.4), "alpha"),
        "hagan_vol[K]": (lambda v: SB.hagan_vol(v, F_S, 1.0, 0.03, 0.5, -0.3, 0.4), "K"),
        "hagan_vol[nu]": (lambda v: SB.hagan_vol(F_S, F_S, 1.0, 0.03, 0.5, -0.3, v), "nu"),
        "hagan_atm_vol": (lambda v: SB.hagan_atm_vol(F_S, v, 0.03, 0.5, -0.3, 0.4), "T"),
        "alpha_from_atm": (lambda v: SB.alpha_from_atm(v, F_S, 1.0, 0.5, -0.3, 0.4), "sigma_atm"),
        "sabr.price": (lambda v: SB.price(F_S, F_S, 1.0, v, 0.03, 0.5, -0.3, 0.4), "r"),
        "sabr_risks": (lambda v: SB.sabr_risks(v, F_S, 1.0, 0.03, 0.03, 0.5, -0.3, 0.4), "F"),
        "density_check": (lambda v: SB.density_check(v, 1.0, 0.03, 0.03, 0.5, -0.3, 0.4), "F"),
        "backbone_beta": (lambda v: SB.backbone_beta([0.05, v, 0.06], [0.2, 0.19, 0.18]), "F"),
        # calibration
        "QuoteSet.from_arrays": (lambda v: C.QuoteSet.from_arrays(tau=[0.5], K=[100.0], F=[100.0], DF=[0.99],
                                                                  right="call", iv=[v], S=100.0), "iv"),
        "latin_hypercube": (lambda v: C.latin_hypercube(3, [0.0], [v]), "ub"),
        "model_chain": (lambda v: C.model_chain(lambda K, t, r: np.full(np.shape(K), 5.0), S=v, r=0.03,
                                                q=0.0, taus=[0.5], strikes=[100.0]), "S"),
        "jump_mean_multiplier": (lambda v: C.jump_mean_multiplier(v, 0.1), "mu_j"),
        "fit_heston[x0]": (lambda v: C.fit_heston(qs, x0={**HP.as_kwargs(), "kappa": v}, n_starts=0), "x0"),
        # attribution.recalibration
        "MarketState": (lambda v: RC.MarketState(S=v, r=0.03, q=0.01, asof=A0), "S"),
        "RecalPositions[K]": (lambda v: RC.RecalPositions(K=[v], expiry=exp, right="call", units=[1.0]), "K"),
        "RecalPositions[units]": (lambda v: RC.RecalPositions(K=[100.0], expiry=exp, right="call", units=[v]),
                                  "units"),
        "recalibration_decomposition": (lambda v: RC.recalibration_decomposition(
            RC.RecalPositions(K=[v], expiry=exp, right="call", units=[1.0]), m0, m1, HP, HP), "K"),
        "CalibratedSurfaceAdapter[K]": (ad, "K"),
        "CalibratedSurfaceAdapter[tau]": (lambda v: CalibratedSurfaceAdapter(surf, tau=v), "tau"),
        # rates
        "box_payoff": (lambda v: Rt.box_payoff(v, 100.0, 125.0), "S_T"),
        "box_rate[B]": (lambda v: Rt.box_rate(v, 25.0, 0.5), "B"),
        "box_rate[tau]": (lambda v: Rt.box_rate(24.0, 25.0, v), "tau"),
        "box_package_from_legs": (lambda v: Rt.box_package_from_legs(v, 1, 1, 1, 1, 1, 1, 1), "c1_bid"),
        "BoxQuote[k2]": (lambda v: Rt.BoxQuote(k1=100.0, k2=v, side="mid", package_price=24.0,
                                              source="complex_order_book", firmness="firm", timestamp=ASOF,
                                              premium_settlement=ASOF, payoff_settlement=ASOF + ONE_DAY), "k2"),
        "BoxConfig": (lambda v: Rt.BoxConfig(half_life_s=v), "half_life_s"),
        # varswaps.convexity
        "cir_laplace[s]": (lambda v: VS.cir_laplace(v, T=0.5, **HK), "s"),
        "cir_laplace[kappa]": (lambda v: VS.cir_laplace(1.0, T=0.5, **{**HK, "kappa": v}), "kappa"),
        "integrated_variance_moments": (lambda v: VS.integrated_variance_moments(T=v, **HK), "T"),
        "vol_swap_strike": (lambda v: VS.vol_swap_strike(v, params=HP), "T"),
        "brockhaus_long": (lambda v: VS.brockhaus_long(v, 1e-4), "k_var"),
        "discrete_monitoring_ratio": (VS.discrete_monitoring_ratio, "n_obs"),
        "capped_variance_expectation": (lambda v: VS.capped_variance_expectation(0.5, v, params=HP), "cap"),
        # models.paths control variates
        "hedge_cv_price[S]": (lambda v: P.hedge_cv_price(v, 100.0, 0.5, 0.03, 0.2, n_steps=2, n_paths=100), "S"),
        "hedge_cv_price[K]": (lambda v: P.hedge_cv_price(100.0, v, 0.5, 0.03, 0.2, n_steps=2, n_paths=100), "K"),
        "se_ladder": (lambda v: P.se_ladder(100.0, 100.0, v, 0.03, 0.2, n_steps=2, n_paths=100), "T"),
    }


@pytest.mark.parametrize("v", [math.inf, -math.inf], ids=["+inf", "-inf"])
def test_d_inf_raises_naming_the_argument_with_no_named_exemption(market, v):
    failures = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for name, (fn, arg) in _d_inf_cases(market).items():
            try:
                fn(v)
            except ValueError as exc:
                if arg not in str(exc):
                    failures.append(f"{name}: ValueError does not name {arg!r}: {exc}")
            except Exception as exc:          # noqa: BLE001 - reported, not swallowed
                failures.append(f"{name}: {type(exc).__name__} instead of ValueError: {exc}")
            else:
                failures.append(f"{name}: {v} accepted")
    assert not failures, "\n".join(failures)


def test_d_inf_covers_every_phase7_module(market):
    names = " ".join(_d_inf_cases(market))
    for must in ("price_grid", "hagan_vol", "box_rate", "cir_laplace", "hedge_cv_price", "VolSurface",
                 "QuoteSet", "recalibration_decomposition", "CalibratedSurfaceAdapter", "se_ladder"):
        assert must in names, must


def test_bx4_nonfinite_package_price_is_flagged_invalid_price_not_raised():
    """§0.3 BX4: the value type accepts ±inf / B ≤ 0 and ``box_rate_points`` flags ``invalid_price`` before the
    kernels (which raise on ±inf, D-inf)."""
    good = _box_quote(24.7)
    for bad in (math.inf, -math.inf):
        q = _box_quote(bad)
        pts = Rt.box_rate_points([good, q], asof=ASOF)
        assert len(pts) == 1 and pts[0].n_quotes == 1
        assert pts[0].diagnostics["flag_counts"]["invalid_price"] == 1
        assert "invalid_price" in pts[0].qc_flags


@pytest.mark.parametrize("make,arg", [
    (lambda: H.HestonParams(kappa=math.nan, theta=0.04, xi=0.5, rho=-0.7, v0=0.04), "kappa"),
    (lambda: SB.SABRParams(alpha=0.03, beta=0.5, rho=math.nan, nu=0.4), "rho"),
    (lambda: Rt.BoxConfig(r_min=math.nan), "r_min"),
    (lambda: RC.MarketState(S=math.nan, r=0.03, q=0.0, asof=A0), "S"),
    (lambda: C.latin_hypercube(3, [0.0], [math.nan]), "ub"),
], ids=["HestonParams", "SABRParams", "BoxConfig", "MarketState", "latin_hypercube"])
def test_contract_terms_refuse_nan_naming_the_argument(make, arg):
    with pytest.raises(ValueError, match=arg):
        make()


@pytest.mark.parametrize("make,arg", [
    (lambda: Rt.box_rate(True, 20.0, 0.5), "B"),
    (lambda: SB.hagan_vol(True, F_S, 1.0, 0.03, 0.5, -0.3, 0.4), "K"),
    (lambda: H.price_grid(100.0, True, 0.5, 0.03, params=HP), "K"),
    (lambda: VS.cir_laplace(True, T=0.5, **HK), "s"),
    (lambda: H.HestonParams(kappa=True, theta=0.04, xi=0.5, rho=-0.7, v0=0.04), "kappa"),
], ids=["box_rate", "hagan_vol", "price_grid", "cir_laplace", "HestonParams"])
def test_bools_are_refused_where_a_number_is_required(make, arg):
    with pytest.raises(ValueError, match=arg):
        make()


# --------------------------------------------------------------------------------------------- #
# D-measure at the new pricing seams; the measure rule for Heston parameters
# --------------------------------------------------------------------------------------------- #
def test_d_measure_new_pricers_set_measure_and_model_id():
    cases = {
        "price_grid": (H.price_grid(100.0, 100.0, 0.5, 0.03, params=HP), "Q-model:heston", "heston"),
        "price_mc_vr": (H.price_mc_vr(100.0, 100.0, 0.5, 0.03, params=HP, n_paths=200, n_steps=4),
                        "Q-model:heston", "heston_mc:conditional_cv"),
        "sabr.price": (SB.price(F_S, F_S, 1.0, 0.03, 0.03, 0.5, -0.3, 0.4), "Q-model:sabr", "sabr"),
        "hedge_cv_price": (P.hedge_cv_price(100.0, 100.0, 0.5, 0.03, 0.2, n_steps=4, n_paths=200), "Q",
                           "paths:hedge_cv:delta_gamma_cv"),
    }
    for name, (res, measure, model_id) in cases.items():
        assert isinstance(res, PricingResult), name
        assert (res.measure, res.model_id) == (measure, model_id), (name, res.measure, res.model_id)


def test_p_labelled_heston_params_are_refused_naming_params_except_simulate_paths():
    p_params = HP.to_p(0.5, provenance="test: a P parameter set")
    assert p_params.measure == "P"
    m0 = RC.MarketState(S=100.0, r=0.03, q=0.01, asof=A0)
    m1 = RC.MarketState(S=101.0, r=0.03, q=0.01, asof=A0 + ONE_DAY)
    pos = RC.RecalPositions(K=[100.0], expiry=[A0 + np.timedelta64(182, "D")], right="call", units=[1.0])
    calls = {
        "price_grid": lambda: H.price_grid(100.0, 100.0, 0.5, 0.03, params=p_params),
        "vega_report": lambda: H.vega_report(100.0, 100.0, 0.5, 0.03, params=p_params),
        "long_maturity_atm_vol": lambda: H.long_maturity_atm_vol(p_params),
        "vol_swap_strike": lambda: VS.vol_swap_strike(0.5, params=p_params),
        "capped_variance_expectation": lambda: VS.capped_variance_expectation(0.5, 0.1, params=p_params),
        "recalibration_decomposition[params0]": lambda: RC.recalibration_decomposition(pos, m0, m1, p_params, HP),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match="params"):
            call()
    # simulate_paths takes P parameters under a P label (HE8)
    paths = H.simulate_paths(p_params, 100.0, 0.5, 4, 10, mu=0.05)
    assert paths.measure == "P"


# --------------------------------------------------------------------------------------------- #
# R3: seed=None records the entropy and replays
# --------------------------------------------------------------------------------------------- #
def _seeded(m) -> dict:
    problem = C.CalibrationProblem(quotes=m["quotes"], model=C.merton_model())
    return {
        "latin_hypercube": (lambda s: C.latin_hypercube(4, [0.0, 1.0], [1.0, 3.0], seed=s),
                            lambda r: r[1]["seed"], lambda r: r[0]),
        "calibrate": (lambda s: C.calibrate(problem, scope="joint", n_starts=1, seed=s),
                      lambda r: r.seed_info["seed"], lambda r: r.x),
        "model_chain": (lambda s: C.model_chain(lambda K, t, r: np.full(np.shape(K), 5.0), S=100.0, r=0.03,
                                                q=0.0, taus=[0.5], strikes=[95.0, 100.0, 105.0], noise=0.01,
                                                seed=s),
                        lambda r: r.diagnostics["seed"], lambda r: np.asarray(r.bid, float)),
        "heston.simulate_paths": (lambda s: H.simulate_paths(HP, 100.0, 0.5, 4, 50, mu=0.05, lam=0.0, seed=s),
                                  lambda r: r.diagnostics["seed"], lambda r: r.S_T),
        "heston.price_mc_vr": (lambda s: H.price_mc_vr(100.0, 100.0, 0.5, 0.03, params=HP, n_paths=200,
                                                       n_steps=4, seed=s),
                               lambda r: r.diagnostics["seed"], lambda r: np.array([r.price, r.stderr])),
        "paths.hedge_cv_price": (lambda s: P.hedge_cv_price(100.0, 100.0, 0.5, 0.03, 0.2, n_steps=4, n_paths=200,
                                                            seed=s),
                                 lambda r: r.diagnostics["seed"], lambda r: np.array([r.price, r.stderr])),
        "paths.se_ladder": (lambda s: P.se_ladder(100.0, 100.0, 0.5, 0.03, 0.2, n_steps=4, n_paths=200, seed=s),
                            lambda r: r.seed_info["seed"], lambda r: r.price),
    }


SEEDED = ("latin_hypercube", "calibrate", "model_chain", "heston.simulate_paths", "heston.price_mc_vr",
          "paths.hedge_cv_price", "paths.se_ladder")


@pytest.mark.parametrize("name", SEEDED)
def test_r3_seed_none_records_entropy_and_replays(market, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        run, seed_of, values = _seeded(market)[name]
        first = run(None)
        seed = seed_of(first)
        assert isinstance(seed, int) and not isinstance(seed, bool), (name, seed)
        again = run(seed)
        assert_close(values(again), values(first), rtol=1e-15, atol=1e-15, label=name)   # deterministic
        gen = run(np.random.default_rng(5))
        assert seed_of(gen) == "generator", (name, seed_of(gen))


def test_r3_default_seed_is_zero():
    for fn in (C.latin_hypercube, C.calibrate, C.model_chain, H.simulate_paths, H.price_mc_vr, P.hedge_cv_price,
               P.se_ladder, C.fit_heston, C.fit_merton, C.fit_smile):
        assert inspect.signature(fn).parameters["seed"].default == 0, fn.__name__


# --------------------------------------------------------------------------------------------- #
# frozen signatures (§0.6, §12): as on the Phase 6 close-out commit
# --------------------------------------------------------------------------------------------- #
_P, _K = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
FROZEN = {
    "heston.price": (H.price, [("S", _P, None), ("K", _P, None), ("T", _P, None), ("r", _P, None),
                               ("q", _P, 0.0), ("right", _P, "call"), ("kappa", _P, 2.0), ("theta", _P, 0.04),
                               ("xi", _P, 0.4), ("rho", _P, -0.7), ("v0", _P, 0.04), ("greeks", _P, False),
                               ("u_max", _P, None), ("n_nodes", _P, None), ("quad_tol", _K, 1e-12),
                               ("max_nodes", _K, 262144)]),
    "heston.price_mc": (H.price_mc, [("S", _P, None), ("K", _P, None), ("T", _P, None), ("r", _P, None),
                                     ("q", _P, 0.0), ("right", _P, "call"), ("kappa", _P, 2.0),
                                     ("theta", _P, 0.04), ("xi", _P, 0.4), ("rho", _P, -0.7), ("v0", _P, 0.04),
                                     ("n_paths", _P, 40000), ("n_steps", _P, 64), ("seed", _P, 0),
                                     # milestone M04 (Andersen QE): keyword-only, appended; defaults keep
                                     # the full-truncation path bit for bit
                                     ("scheme", _K, "full_truncation"), ("martingale_correction", _K, True)]),
    "monte_carlo.price": (MC.price, [("S", _P, None), ("K", _P, None), ("T", _P, None), ("r", _P, None),
                                     ("sigma", _P, None), ("q", _P, 0.0), ("right", _P, "call"),
                                     ("n_paths", _P, 100000), ("antithetic", _P, True),
                                     ("control_variate", _P, True), ("seed", _P, 0), ("greeks", _P, False),
                                     ("gamma_method", _P, "pathwise_lr"), ("cv_beta", _P, None)]),
    "paths.simulate_paths": (P.simulate_paths, [("S0", _P, None), ("T", _P, None), ("n_steps", _P, None),
                                                ("n_paths", _P, None), ("model", _K, "gbm"), ("mu", _K, None),
                                                ("sigma", _K, None), ("lam", _K, None), ("mu_j", _K, None),
                                                ("delta", _K, None), ("barrier", _K, None),
                                                ("antithetic", _K, False), ("seed", _K, 0), ("measure", _K, "P"),
                                                ("r", _K, None), ("q", _K, None), ("batch_size", _K, None)]),
    "paths.path_expectation": (P.path_expectation, [("payoff", _P, None), ("S0", _P, None), ("T", _P, None),
                                                    ("n_steps", _P, None), ("n_paths", _P, None),
                                                    ("model", _K, "gbm"), ("mu", _K, None), ("sigma", _K, None),
                                                    ("lam", _K, None), ("mu_j", _K, None), ("delta", _K, None),
                                                    ("barrier", _K, None), ("antithetic", _K, False),
                                                    ("discount", _K, 1.0), ("seed", _K, 0), ("measure", _K, "P"),
                                                    ("r", _K, None), ("q", _K, None), ("batch_size", _K, None)]),
    "vol.implied_vol": (implied_vol, [("price", _P, None), ("S", _P, None), ("K", _P, None), ("T", _P, None),
                                      ("r", _P, None), ("q", _P, 0.0), ("right", _P, "call"),
                                      ("return_info", _K, False), ("tol", _K, 1e-12), ("max_iter", _K, 100)]),
    "varswaps.mtm.mark_variance_swap": (mtm.mark_variance_swap, [
        ("terms", _P, None), ("realized_elapsed", _K, None), ("n_elapsed", _K, None),
        ("fair_var_pts_remaining", _K, None), ("discount", _K, None), ("tau_remaining", _K, None),
        ("fair_measure", _K, "Q-model-free")]),
    "structures.roll.solve_plug": (roll.solve_plug, [
        ("terms", _P, None), ("pricer", _P, None), ("bracket", _K, roll.DEFAULT_BRACKET),
        ("xtol", _K, roll.DEFAULT_XTOL), ("greeks", _K, False), ("order", _K, 1), ("conventions", _K, None),
        ("on_deep_leg", _K, "raise")]),
}
#: parameters whose default has no literal value (required, or an object default)
_REQUIRED = {("paths.simulate_paths", "mu"), ("paths.simulate_paths", "sigma"),
             ("paths.path_expectation", "mu"), ("paths.path_expectation", "sigma"),
             ("varswaps.mtm.mark_variance_swap", "realized_elapsed"),
             ("varswaps.mtm.mark_variance_swap", "fair_var_pts_remaining"),
             ("varswaps.mtm.mark_variance_swap", "discount")}


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_frozen_signatures_are_unchanged(name):
    fn, expected = FROZEN[name]
    params = list(inspect.signature(fn).parameters.values())
    assert [p.name for p in params] == [e[0] for e in expected], name
    for p, (pname, kind, default) in zip(params, expected):
        assert p.kind == kind, (name, pname, p.kind)
        if default is None and p.default is inspect.Parameter.empty:
            continue
        if (name, pname) in _REQUIRED:
            assert p.default is inspect.Parameter.empty, (name, pname)
        elif pname == "conventions":
            assert type(p.default).__name__ == "ConventionSet", (name, pname)
        else:
            assert p.default == default and type(p.default) is type(default), (name, pname, p.default)


# --------------------------------------------------------------------------------------------- #
# CH3: every keyword of the least_squares call explicit (AST)
# --------------------------------------------------------------------------------------------- #
CH3_KEYWORDS = {"jac": "'2-point'", "bounds": None, "method": "'trf'", "x_scale": "'jac'", "loss": "'linear'",
                "f_scale": "1.0", "ftol": None, "xtol": None, "gtol": None, "max_nfev": None, "diff_step": "None",
                "verbose": "0"}


def test_ch3_least_squares_call_has_every_keyword_explicit():
    tree = ast.parse((PKG_ROOT / "calibration" / "least_squares.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and ((isinstance(n.func, ast.Name) and n.func.id == "least_squares")
                  or (isinstance(n.func, ast.Attribute) and n.func.attr == "least_squares"))]
    assert len(calls) == 1, f"expected one least_squares call, found {len(calls)}"
    call = calls[0]
    assert len(call.args) == 2, "least_squares(fun, x0, ...) with every other argument a keyword"
    kws = {k.arg: ast.unparse(k.value) for k in call.keywords}
    assert None not in kws, "no **kwargs expansion"
    assert set(kws) == set(CH3_KEYWORDS), sorted(set(kws) ^ set(CH3_KEYWORDS))
    for k, v in CH3_KEYWORDS.items():
        if v is not None:
            assert kws[k].replace('"', "'") == v, (k, kws[k])
    assert "callback" not in kws
    # and in every other calibration module: no direct optimizer call (one CH3 call site)
    for path in sorted((PKG_ROOT / "calibration").glob("*.py")):
        if path.name == "least_squares.py":
            continue
        other = [n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.Call)
                 and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("least_squares", "minimize")]
        assert not other, path.name


# --------------------------------------------------------------------------------------------- #
# point in time: CH10, RC2, BX4
# --------------------------------------------------------------------------------------------- #
def _quotes_at(market, asof) -> C.QuoteSet:
    design, iv = market["heston_design_iv"]
    return C.QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                                  right=np.where(design.call, "call", "put"), iv=iv, S=design.S, asof=asof)


def test_pit_ch10_warm_start_dated_after_the_quotes_raises(market):
    prior = market["merton"]                                       # asof = ASOF
    later_q = C.QuoteSet.from_arrays(tau=market["quotes"].tau, K=market["quotes"].K, F=market["quotes"].F,
                                     DF=market["quotes"].DF, right=market["quotes"].right,
                                     iv=market["quotes"].iv, S=market["quotes"].S, asof=ASOF - ONE_DAY)
    with pytest.raises(ValueError, match="warm_start"):
        C.fit_merton(later_q, warm_start=prior, n_starts=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        same = C.fit_merton(market["quotes"], warm_start=prior, n_starts=0)      # dated at asof: accepted
        later = C.fit_merton(C.QuoteSet.from_arrays(tau=market["quotes"].tau, K=market["quotes"].K,
                                                    F=market["quotes"].F, DF=market["quotes"].DF,
                                                    right=market["quotes"].right, iv=market["quotes"].iv,
                                                    S=market["quotes"].S, asof=ASOF + ONE_DAY),
                             warm_start=prior, n_starts=0)
    # the quotes' own date moving later (the prior unchanged) does not move the fit
    assert_close(later.result.x, same.result.x, rtol=1e-15, atol=1e-15)


def test_pit_ch10_harness_warm_start_rule(market):
    hf = market["heston"]                                          # asof = ASOF
    problem = C.CalibrationProblem(quotes=_quotes_at(market, ASOF - np.timedelta64(1, "us")),
                                   model=C.heston_model())
    with pytest.raises(ValueError, match="warm_start"):
        C.calibrate(problem, scope="joint", warm_start=hf, n_starts=0)


def test_pit_rc2_fit_dated_after_its_market_state_raises(market):
    hf = market["heston"]                                          # a joint HestonFit dated ASOF
    m0 = RC.MarketState(S=100.0, r=0.03, q=0.01, asof=ASOF - ONE_DAY)
    m1 = RC.MarketState(S=101.0, r=0.03, q=0.01, asof=ASOF)
    pos = RC.RecalPositions(K=[100.0], expiry=[ASOF + np.timedelta64(182, "D")], right="call", units=[1.0])
    for allow in (False, True):
        with pytest.raises(ValueError, match="params0"):
            RC.recalibration_decomposition(pos, m0, m1, hf, hf, allow_stale_params=allow)
    # dated at the market state: accepted; the decomposition does not depend on later fits
    ok = RC.recalibration_decomposition(pos, RC.MarketState(S=100.0, r=0.03, q=0.01, asof=ASOF),
                                        RC.MarketState(S=101.0, r=0.03, q=0.01, asof=ASOF + ONE_DAY), hf, hf,
                                        allow_stale_params=True, greeks=("price",), taylor=False)
    assert ok.diagnostics["stale_params"] == ("params1",)


def test_pit_bx4_future_dated_quotes_are_ignored_counted_and_cannot_move_outputs():
    base = [_box_quote(24.70, side="bid"), _box_quote(24.72, side="ask"), _box_quote(24.45, side="mid", days=182)]
    later = ASOF + np.timedelta64(5, "m")
    fut = [_box_quote(24.10, side="bid", stamp=later), _box_quote(23.0, side="mid", days=300, stamp=later)]
    fut_perturbed = [dataclasses.replace(fut[0], package_price=20.0),
                     dataclasses.replace(fut[1], package_price=-3.0)]
    a = Rt.box_rate_points(base + fut, asof=ASOF)
    b = Rt.box_rate_points(base + fut_perturbed, asof=ASOF)
    c = Rt.box_rate_points(base, asof=ASOF)
    assert len(a) == len(b) == len(c) == 2
    for pa, pb, pc in zip(a, b, c):
        assert pa.diagnostics["n_future_dated"] == 2 and pb.diagnostics["n_future_dated"] == 2
        assert pa.to_record() == pb.to_record()
        for f in ("rate_bid", "rate_mid", "rate_ask", "tau"):
            x, y = getattr(pa, f), getattr(pc, f)
            assert math.isnan(x) == math.isnan(y), f
            if not math.isnan(x):
                assert_close(x, y, rtol=1e-15, atol=1e-15, label=f)


def test_pit_asof_and_snapshot_id_are_recorded_on_fits_and_surfaces(market):
    assert market["surface"].asof == ASOF and market["surface"].snapshot_id
    assert market["merton"].asof == ASOF and market["merton"].snapshot_id == market["surface"].snapshot_id
    assert market["heston"].asof == ASOF and market["heston"].snapshot_id == "oracle:p7_contract"
    assert market["heston"].result.asof == ASOF


# --------------------------------------------------------------------------------------------- #
# Appendix A goldens, re-asserted from _p7_oracle
# --------------------------------------------------------------------------------------------- #
def _flat_chain(sigmas_by_tau, S=100.0, r=0.0, q=0.0):
    taus = sorted(sigmas_by_tau)
    return synthetic.bs_chain(S, r, q, lambda K_, t: np.vectorize(lambda tt: sigmas_by_tau[min(
        taus, key=lambda x: abs(x - tt))])(t) + 0.0 * K_, taus, np.linspace(60.0, 160.0, 41), rel_spread=0.0,
        asof=ASOF)


def test_golden_sf_g4_total_variance_time_interpolation():
    g = OSF.GOLDENS["SF-G4"]
    s, v = g.setup, g.values
    surf = SF.build_surface(_flat_chain({s["tau1"]: s["sigma1"], s["tau2"]: s["sigma2"]}), forward="parity")
    k0 = 0.0
    assert_close(surf.total_variance(k0, s["tau"]), v["w"], rtol=1e-9, label="w(0.5)")
    assert_close(surf.total_variance(k0, s["tau"]),
                 OSF.total_variance_time(v["w1"], s["tau1"], v["w2"], s["tau2"], s["tau"]), rtol=1e-9)
    assert_close(surf.iv(surf.forward(s["tau"]), s["tau"]), v["sigma"], rtol=1e-9, label="sigma(0.5)")


def test_golden_sf_g7_calendar_violation_is_flagged():
    g = OSF.GOLDENS["SF-G7"]
    s, v = g.setup, g.values
    assert v["violation"] and v["w_short"] > v["w_long"]
    surf = SF.build_surface(_flat_chain({s["tau_short"]: s["sigma_short"], s["tau_long"]: s["sigma_long"]}))
    checks = {f.check for f in surf.arbitrage.findings}
    assert any("calendar" in c for c in checks), checks
    assert not surf.arbitrage.passed
    with pytest.raises(SF.SurfaceArbitrageError):
        SF.build_surface(_flat_chain({s["tau_short"]: s["sigma_short"], s["tau_long"]: s["sigma_long"]}),
                         arbitrage="raise")


def test_golden_sf_g5_durrleman_g_at_the_svi_minimum():
    g = OSF.GOLDENS["SF-G5"]
    s, v = g.setup, g.values
    k = v["k_min"]
    a, b, rho, mm, sig = s["a"], s["b"], s["rho"], s["m"], s["sigma"]
    x = k - mm
    root = math.sqrt(x * x + sig * sig)
    w = a + b * (rho * x + root)
    dw = b * (rho + x / root)
    d2w = b * sig * sig / root ** 3
    assert_close(SF.durrleman_g(k, w, dw, d2w), v["g_min"], rtol=1e-9, label="g_min")
    assert_close(SF.durrleman_g(k, w, dw, d2w), OSF.durrleman_g(k, w, dw, d2w), rtol=1e-13)
    assert all(SF.lee_slope_ok(np.array(v["wing_slopes"])))


def test_golden_sf_g8_rho0_symmetry_through_price_grid():
    g = OH.GOLDENS["SF-G8"]
    s = g.setup
    params = H.HestonParams(kappa=s["kappa"], theta=s["theta"], xi=s["xi"], rho=0.0, v0=s["v0"])
    F, T = s["F"], s["T"]
    for k in s["k"]:
        gv = g.values[repr(k)]
        Kp, Km = F * math.exp(k), F * math.exp(-k)
        cp = H.price_grid(F, np.array([Kp, Km]), T, 0.0, 0.0, params=params).price
        ivs = np.asarray(implied_vol(cp, F, np.array([Kp, Km]), T, 0.0), float).reshape(-1)
        assert_close(ivs, [gv["iv_plus"], gv["iv_minus"]], rtol=1e-9, label=f"k {k}")
        assert_close(ivs[0], ivs[1], rtol=1e-11, label="rho = 0 symmetry")


def test_golden_sf_g9_smile_dynamics_rules():
    v = OSF.GOLDENS["SF-G9"].values
    for rule, beta in v["beta_input"].items():
        assert_close(SF.smile_dynamics_beta(-0.088, rule), beta, atol=1e-15, label=rule)


def test_golden_ch_g3_latin_hypercube():
    v = OC.GOLDENS["CH-G3"].values
    u, info = C.latin_hypercube(5, np.zeros(4), np.ones(4), seed=0)
    assert_close(u, np.array(v["u_5x4"]), rtol=1e-15, atol=1e-15)
    u7, _ = C.latin_hypercube(7, np.zeros(3), np.ones(3), seed=0)
    assert_close(u7, np.array(v["u_7x3"]), rtol=1e-15, atol=1e-15)
    lb = np.array([C.HESTON_BOUNDS[n][0] for n in OC.HESTON_NAMES])
    ub = np.array([C.HESTON_BOUNDS[n][1] for n in OC.HESTON_NAMES])
    x, _ = C.latin_hypercube(5, lb, ub, seed=0)
    assert_close(x, np.array(v["heston_starts_seed0"]), rtol=1e-14)


def test_golden_ch_g4_heston_identifiability_per_slice_and_joint():
    """HP-30: per-slice five-parameter cond_n > 1e2 with |corr(θ, v0)| > 0.99; joint well identified."""
    v = OC.GOLDENS["CH-G4"].values
    s = OC.GOLDENS["CH-G4"].setup
    truth = dict(zip(OC.HESTON_NAMES, s["truth"]))
    design = OC.design_heston(taus=(0.5,), n=s["n_strikes"])
    iv = np.asarray(OC.heston_quotes(s["truth"], design).iv, float)
    q = C.QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                               right=np.where(design.call, "call", "put"), iv=iv, S=design.S, weights="unit",
                               asof=ASOF)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rep = C.identifiability(C.CalibrationProblem(quotes=q, model=C.heston_model()), truth)
    cond, corr_tv, _ = v["slice"][0.5]
    assert_close(rep.cond_n, cond, rtol=1e-2, label="cond_n tau .5")
    assert rep.weakly_identified and rep.cond_n > 1e2
    i, j = OC.HESTON_NAMES.index("theta"), OC.HESTON_NAMES.index("v0")
    assert abs(rep.corr[i, j]) > 0.99 and np.sign(rep.corr[i, j]) == np.sign(corr_tv)


def test_golden_ft_g6_variance_matched_merton_start():
    g = OC.GOLDENS["FT-G6"]
    design = OC.design_set_a()
    quotes = OC.merton_quotes(g.setup["truth"], design)
    q = C.QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                               right=np.where(design.call, "call", "put"), iv=np.asarray(quotes.iv, float),
                               S=design.S, asof=ASOF)
    start = C.merton_start(q)
    assert_close(start["sigma"], g.values["sigma0"], rtol=1e-9, label="sigma0")
    assert start["fallback"] is False


def test_golden_ft_g7_merton_identification_cond_n():
    v = OC.GOLDENS["FT-G7"].values
    s = OC.GOLDENS["FT-G7"].setup
    truth = dict(zip(("sigma", "lam", "mu_j", "delta"), s["truth"]))
    design = OC.design_set_a()
    iv = np.asarray(OC.merton_quotes(s["truth"], design).iv, float)
    q = C.QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                               right=np.where(design.call, "call", "put"), iv=iv, S=design.S, weights="unit",
                               asof=ASOF)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rep = C.identifiability(C.CalibrationProblem(quotes=q, model=C.merton_model()), truth)
    assert_close(rep.cond_n, v["by_taus"][(0.25, 0.5, 1.0)][0], rtol=1e-2, label="joint cond_n")


def test_golden_he_g2_price_grid_values_and_time_scaling():
    g = OH.GOLDENS["HE-G2"]
    s, v = g.setup, g.values
    params = H.HestonParams(kappa=s["kappa"], theta=s["theta"], xi=s["xi"], rho=s["rho"], v0=s["v0"])
    K = np.array(s["K"])
    res = H.price_grid(s["S"], K, s["T"], s["r"], s["q"], params=params)
    assert_close(res.price, v["V"], rtol=1e-9, label="V")
    c = 4.0
    sc = OH.time_scaled_params(c, s["kappa"], s["theta"], s["xi"], s["rho"], s["v0"])
    scaled = H.HestonParams(**{n: sc[n] for n in OH.PARAM_NAMES})
    res_c = H.price_grid(s["S"], K, c * s["T"], s["r"] / c, s["q"] / c, params=scaled)   # V(cT, r/c, q/c; p/c)
    assert_close(res_c.price, v["V_time_scaled"][c], rtol=1e-9, label="time scaled c = 4")


def test_golden_he_g4_xi0_closed_forms():
    g = OH.GOLDENS["HE-G4"]
    s, v = g.setup, g.values
    params = H.HestonParams(kappa=s["kappa"], theta=s["theta"], xi=0.0, rho=s["rho_for_dxi"], v0=s["v0"])
    rep = H.vega_report(s["S"], s["K"], s["T"], s["r"], s["q"], params=params)
    assert_close(rep.price, v["price"], rtol=1e-12, label="price")
    for f in ("dv0", "dtheta", "parallel_var", "vega_sqrt_v0", "d_sqrt_theta", "parallel_vol", "dkappa"):
        assert_close(getattr(rep, f), v[f], rtol=1e-6, label=f)     # bump Greeks vs the chain-rule closed forms
    assert_close(rep.drho, 0.0, atol=1e-10, label="drho at xi = 0")


def test_golden_he_g5_g6_four_way_vega_and_model_iv():
    g5, g6 = OH.GOLDENS["HE-G5"], OH.GOLDENS["HE-G6"]
    s = g5.setup
    params = H.HestonParams(kappa=s["kappa"], theta=s["theta"], xi=s["xi"], rho=s["rho"], v0=s["v0"])
    rep = H.vega_report(s["S"], np.array(s["K"]), s["T"], s["r"], s["q"], params=params, include_bs_vega=True)
    assert_close(rep.price, g5.values["price"], rtol=1e-12, label="price")
    for f in ("dv0", "dtheta", "dxi", "drho", "dkappa", "rho_r", "epsilon", "vega_sqrt_v0", "parallel_var",
              "parallel_vol", "d_sqrt_theta", "rho_b"):
        assert_close(getattr(rep, f), g5.values[f], rtol=2e-6, label=f)
    assert_close(rep.model_iv, g6.values["model_iv"], rtol=1e-9, label="model_iv")
    assert_close(rep.bs_vega_at_model_iv, g6.values["bs_vega_at_model_iv"], rtol=1e-8, label="bs vega")


def test_golden_he_g7_forde_jacquier_sigma_inf():
    v = OH.GOLDENS["HE-G7"].values
    for name, vals in OH.GOLDENS["HE-G7"].setup["sets"].items():
        out = H.long_maturity_atm_vol(_hp(vals))
        assert_close(out, v[name]["sigma_inf"], rtol=1e-10, label=name)


def test_golden_he_g12_eq27_wrappers():
    s, v = OH.GOLDENS["HE-G12"].setup, OH.GOLDENS["HE-G12"].values
    q = H.HestonParams.from_p(kappa=s["kappa_p"], theta=s["theta_p"], lam=s["lam"], xi=0.5, rho=-0.7,
                              v0=s["v0"], provenance="test: HE-G12")
    assert q.measure == "Q-model:heston"
    assert_close([q.kappa, q.theta], [v["kappa_q"], v["theta_q"]], rtol=1e-15)
    back = q.to_p(s["lam"], provenance="test: HE-G12 back")
    assert_close([back.kappa, back.theta], [s["kappa_p"], s["theta_p"]], rtol=1e-15)


def test_golden_he_g9_vc_g3_integrated_variance_moments():
    v9 = OH.GOLDENS["HE-G9"].values
    s9 = OH.GOLDENS["HE-G9"].setup
    m = VS.integrated_variance_moments(kappa=s9["kappa"], theta=s9["theta"], xi=s9["xi"], v0=s9["v0"],
                                       T=s9["T"])
    assert_close(m.mean_int_v, v9["E_int_v"], rtol=1e-13)
    assert_close(m.var_int_v, v9["Var_int_v"], rtol=1e-10)
    v3 = OV.GOLDENS["VC-G3"].values
    m9 = VS.integrated_variance_moments(kappa=2.0, theta=0.04, xi=0.4, v0=0.09, T=1.0)
    assert_close(m9.var_int_v, v3["var_int_v_xi0.4_v0_0.09"], rtol=1e-10)
    assert_close(m9.mean_int_v, v3["mean_int_v_v0_0.09"], rtol=1e-13)


def test_golden_rc_g1_recalibration_corners_and_components():
    g = OH.GOLDENS["RC-G1"].values["price"]
    half_year = np.timedelta64(int(round(0.5 * 365.0 * 86400e6)), "us")
    pos = RC.RecalPositions(K=list(OH.RC_K), expiry=[A0 + half_year] * 3, right="call", units=[1.0] * 3)
    m0 = RC.MarketState(S=OH.RC_M0[0], r=OH.RC_R, q=OH.RC_Q, asof=A0)
    m1 = RC.MarketState(S=OH.RC_M1[0], r=OH.RC_R, q=OH.RC_Q, asof=A0 + ONE_DAY)
    r = RC.recalibration_decomposition(pos, m0, m1, _hp(OH.RC_P0), _hp(OH.RC_P1), greeks=("price",),
                                       taylor=False)
    assert_close(r.G00["price"], g["V"]["m0,p0"], rtol=1e-9)
    assert_close(r.G11["price"], g["V"]["m1,p1"], rtol=1e-9)
    for f in ("market", "calibration"):
        assert_close(r.market_first["price"][f], g["market_first"][f], rtol=1e-9, label=f)
        assert_close(r.calibration_first["price"][f], g["calibration_first"][f], rtol=1e-9, label=f)
        assert_close(r.shapley["price"][f], g["shapley"][f], rtol=1e-9, label=f)
    assert_close(r.order_gap["price"], g["order_gap"], rtol=1e-9)


def test_golden_sb_g1_g3_g6_hagan_and_black():
    g1, g3, g6 = (OS.GOLDENS[k] for k in ("SB-G1", "SB-G3", "SB-G6"))
    s1 = g1.setup
    vols = SB.hagan_vol(np.array(s1["K"]), s1["F"], s1["T"], s1["alpha"], s1["beta"], s1["rho"], 0.0)
    assert_close(vols, g1.values["sigma_B_nu0"], rtol=1e-14, label="nu = 0")
    sym = s1["symmetry"]
    sv = SB.hagan_vol(np.array(sym["K"]), sym["F"], sym["T"], sym["alpha"], sym["beta"], sym["rho"], sym["nu"])
    assert_close(sv, [g1.values["symmetry_K80"], g1.values["symmetry_K125"]], rtol=1e-13)
    F, T, r, a, b, rho, nu = OS.S2
    assert_close(SB.hagan_atm_vol(F, T, a, b, rho, nu), g3.values["sigma_atm"], rtol=1e-13)
    near = F * np.array(g3.setup["near_atm_K_over_F"])
    assert_close(SB.hagan_vol(near, F, T, a, b, rho, nu), g3.values["near_atm"], rtol=1e-12)
    tiny = F * np.array(g3.setup["tiny_K_over_F"])
    assert_close(SB.hagan_vol(tiny, F, T, a, b, rho, nu), g3.values["decimal_1e-12"], rtol=1e-12)
    for name in ("S1", "S2"):
        F, T, r, a, b, rho, nu = getattr(OS, name)
        assert_close(SB.hagan_vol(F, F, T, a, b, rho, nu), g6.values[name]["sigma_B_atm"], rtol=1e-13)
        for right in ("call", "put"):
            assert_close(SB.price(F, F, T, r, a, b, rho, nu, right).price, g6.values[name][f"{right}_atm"],
                         rtol=1e-12, label=f"{name} {right}")


def test_golden_sb_g4_g5_breakdown_guard_and_alpha_branch_rule():
    g4, g5 = OS.GOLDENS["SB-G4"], OS.GOLDENS["SB-G5"]
    s = g4.setup
    vols, info = SB.hagan_vol(np.array(s["K"]), s["F"], s["T"], s["alpha"], s["beta"], s["rho"], s["nu"],
                              return_info=True)
    assert np.all(np.isnan(vols))
    assert tuple(np.asarray(info["code"]).tolist()) == g4.values["codes"]
    F, T, r, a, b, rho, nu = OS.S2
    alpha = SB.alpha_from_atm(SB.hagan_atm_vol(F, T, a, b, rho, nu), F, T, b, rho, nu)
    assert_close(alpha, g5.values["alpha"], rtol=1e-12)
    for key in ("beta0.5", "beta1"):
        F, T, beta, rho, nu = g5.setup["branch"][key]["F_T_beta_rho_nu"]
        sig = np.array(g5.setup["branch"][key]["sigma_atm"])
        al, info = SB.alpha_from_atm(sig, F, T, beta, rho, nu, return_info=True)
        exp = np.array(g5.values[key]["alpha"], float)
        assert_close(al[:2], exp[:2], rtol=1e-10, label=key)
        assert np.isnan(al[2]) and np.asarray(info["code"])[2] == "sigma_atm_above_branch_max", key
        assert_close(np.asarray(info["branch_max"], float)[2], g5.values[key]["branch_max"], rtol=1e-9)


def test_golden_sb_g7_g9_g10_deltas_vegas_and_risks():
    g7, g9, g10 = (OS.GOLDENS[k] for k in ("SB-G7", "SB-G9", "SB-G10"))
    for name in ("S1", "S2"):
        F, T, r, a, b, rho, nu = getattr(OS, name)
        K = np.array(g7.setup[f"{name}_K"])
        for right in ("call", "put"):
            res = SB.price(F, K, T, r, a, b, rho, nu, right, greeks=True)
            for key, gold in g7.values[f"{name}_{right}"].items():
                assert_close(res.greeks.extras[key], gold, rtol=1e-7, label=f"{name} {right} {key}")
            for key in ("vega_hagan", "vega_alpha", "vega_proportional"):
                assert_close(res.greeks.extras[key], g9.values[f"{name}_{right}"][key], rtol=1e-6,
                             label=f"{name} {right} {key}")
            assert_close(res.greeks.vega, g9.values[f"{name}_{right}"]["vega_black"], rtol=1e-9,
                         label="Black vega")
            rk = SB.sabr_risks(F, K, T, r, a, b, rho, nu, right)
            assert_close(rk.rho_risk, g10.values[f"{name}_{right}"]["rho_risk"], rtol=1e-6, atol=1e-12)
            assert_close(rk.nu_risk, g10.values[f"{name}_{right}"]["nu_risk"], rtol=1e-6, atol=1e-12)
            rka = SB.sabr_risks(F, K, T, r, a, b, rho, nu, right, hold="atm")
            assert_close(rka.rho_risk, g10.values[f"{name}_{right}"]["rho_risk_atm"], rtol=1e-6, atol=1e-9)
            assert_close(rka.nu_risk, g10.values[f"{name}_{right}"]["nu_risk_atm"], rtol=1e-6, atol=1e-9)


def test_golden_sb_g8_gamma_theta_rho():
    g = OS.GOLDENS["SB-G8"].values
    F, T, r, a, b, rho, nu = OS.S1
    res = SB.price(F, F, T, r, a, b, rho, nu, greeks=True)
    assert_close(res.greeks.gamma, g["gamma_alpha_fixed_h1e-7"], rtol=1e-6, label="gamma")
    assert_close(res.greeks.theta, g["theta"], rtol=1e-7, label="theta")
    assert_close(res.greeks.rho, g["rho"], rtol=1e-12, label="rho = -T V")


def test_golden_sb_g11_density_crossing_and_sb_g15_backbone():
    g = OS.GOLDENS["SB-G11"]
    s = g.setup
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SB.SABRDensityWarning)
        dc = SB.density_check(s["f"], s["T"], 0.0, s["alpha"], s["beta"], s["rho"], s["nu"], span=s["span"],
                              n=401)
    assert dc.passed is False and len(dc.negative_intervals) == 1
    assert_close(dc.negative_intervals[0][1], g.values["K_star"], rtol=1e-3, label="K*")
    for key, vals in s["no_negative_sets"].items():
        if len(vals) == 6:
            F, T, a, b, rho, nu = vals
            r = 0.0
        else:
            F, T, r, a, b, rho, nu = vals
        assert SB.density_check(F, T, r, a, b, rho, nu).passed, key
    g15 = OS.GOLDENS["SB-G15"]
    Fs = np.linspace(0.03, 0.07, 41)
    for beta, key in ((0.0, "beta0"), (0.5, "beta0.5")):
        atm = SB.hagan_atm_vol(Fs, g15.setup["T"], g15.setup["alpha"], beta, g15.setup["rho"], g15.setup["nu"])
        fit = SB.backbone_beta(Fs, atm)
        assert_close(fit.beta, g15.values[key]["corrected_beta_hat"], rtol=1e-9, atol=1e-12, label=key)
        assert_close(fit.se, g15.values[key]["corrected_se"], rtol=1e-6, label=key)


def test_golden_bx_g1_g5_box_rates():
    v1, s1 = ORt.GOLDENS["BX-G1"].values, ORt.GOLDENS["BX-G1"].setup
    assert_close(Rt.box_rate(s1["bid"], s1["D"], s1["tau"]), v1["borrow"], rtol=1e-14)
    assert_close(Rt.box_rate(s1["ask"], s1["D"], s1["tau"]), v1["lend"], rtol=1e-14)
    v5, s5 = ORt.GOLDENS["BX-G5"].values, ORt.GOLDENS["BX-G5"].setup
    rates = Rt.box_rate(np.array(s5["B"]), s5["D"], s5["tau"])
    assert_close(rates, [v5["r_20.05"], v5["r_20"], v5["r_19.999"]], rtol=1e-12, atol=1e-15)


def test_golden_bx_g4_leg_combined_package_and_bx_g10_payoff():
    s, v = ORt.GOLDENS["BX-G4"].setup, ORt.GOLDENS["BX-G4"].values
    h = s["half_spread"]
    bid, ask, mid = Rt.box_package_from_legs(v["C1"] - h, v["C1"] + h, v["C2"] - h, v["C2"] + h, v["P1"] - h,
                                             v["P1"] + h, v["P2"] - h, v["P2"] + h)
    assert_close([bid, mid, ask], [v["bid"], v["mid"], v["ask"]], rtol=1e-13)
    ST = np.linspace(0.0, 400.0, 40001)
    assert_close(Rt.box_payoff(ST, 90.0, 110.0), np.full(ST.size, 20.0), atol=1e-13)


def test_golden_bx_g6_g7_curves_and_theo_deviation():
    g6, g7 = ORt.GOLDENS["BX-G6"], ORt.GOLDENS["BX-G7"]
    D = g6.setup["D"]
    quotes = [_box_quote(m, days=d, k2=100.0 + D) for m, d in zip(g6.values["box_mids"], g6.setup["days"])]
    pts = Rt.box_rate_points(quotes, asof=ASOF)
    assert_close([p.rate_mid for p in pts], g6.setup["zeros"], rtol=1e-12)
    cv = Rt.box_curves(pts)
    t120 = g6.setup["query_days"] / 365.0
    assert_close(cv.mid.zero(t120), g6.values["zero_120d"], rtol=1e-12)
    d1, d2 = g6.setup["forward_days"]
    assert_close(cv.mid.forward_rate(d1 / 365.0, d2 / 365.0, "continuous"), g6.values["forward_91_182"],
                 rtol=1e-12)
    s7, v7 = g7.setup, g7.values
    days = s7["days"]
    curve = DiscountCurve.from_zero_rates([days / 365.0, 2 * days / 365.0], [s7["curve_simple_act360"]] * 2,
                                          convention="simple_act360")
    box = _box_quote(D * math.exp(-s7["box_continuous"] * days / 365.0), days=days, k2=100.0 + D)
    rep = Rt.theo_deviation(Rt.box_rate_points([box], asof=ASOF), {"curve": curve})
    assert_close(rep.delta_mid, [v7["delta"]], rtol=1e-6, label="+6.38 bp theo basis")


def test_golden_vc_g1_g2_vol_swap_strike_and_brockhaus_long():
    v1, s1 = OV.GOLDENS["VC-G1"].values, OV.GOLDENS["VC-G1"].setup
    v2 = OV.GOLDENS["VC-G2"].values
    for xi, kv, kbl, unreliable in zip(s1["xi"], v1["k_vol"], v2["k_vol_bl"], v2["taylor_unreliable"]):
        r = VS.vol_swap_strike(s1["T"], kappa=s1["kappa"], theta=s1["theta"], xi=xi, v0=s1["v0"], rho=0.0)
        assert_close(r.k_vol, kv, rtol=1e-9, label=f"k_vol xi {xi}")
        assert_close(r.k_var, v1["k_var"], rtol=1e-14)
        assert_close(r.brockhaus_long, kbl, rtol=1e-9, label=f"BL xi {xi}")
        assert r.taylor_unreliable is unreliable, xi


def test_golden_vc_g6_discrete_monitoring_floor():
    s, v = OV.GOLDENS["VC-G6"].setup, OV.GOLDENS["VC-G6"].values
    assert_close(VS.discrete_monitoring_ratio(np.array(s["n_obs"])), v["ratio"], rtol=1e-12)


def test_golden_vc_g9_capped_variance():
    s, v = OV.GOLDENS["VC-G9"].setup, OV.GOLDENS["VC-G9"].values
    for xi, cap_value in zip(s["xi"], v["cap_value_c0.25"]):
        res = VS.capped_variance_expectation(s["T"], s["cap"], kappa=s["kappa"], theta=s["theta"], xi=xi,
                                             v0=s["v0"], rho=0.0)
        assert_close(res.cap_value, cap_value, rtol=1e-7, atol=1e-12, label=f"xi {xi}")
    for xi, e_min in zip(s["xi"], v["e_min_c0.04"]):
        res = VS.capped_variance_expectation(s["T"], s["cap_at_mean"], kappa=s["kappa"], theta=s["theta"],
                                             xi=xi, v0=s["v0"], rho=0.0)
        assert_close(res.e_min, e_min, rtol=1e-8, label=f"E min xi {xi}")


def test_golden_cv_g3_se_ladder_floors_reduced():
    """CV-G3 (MC, MS-38), reduced: one cell at 20k paths; variance-reduction floors at about half the oracle's
    100k-path ratios (§13.4), and the prices within a Bonferroni band of Black-Scholes."""
    g = OM.GOLDENS["CV-G3"]
    s = g.setup
    vals = g.values[(100.0, "call")]
    lad = P.se_ladder(s["S"], 100.0, s["T"], s["r"], s["sigma"], s["q"], "call", n_steps=s["n_steps"],
                      n_paths=20000, seed=21)
    vrf = dict(zip(lad.estimators, np.asarray(lad.vrf, float)))
    for est in ("delta_cv", "delta_gamma_cv", "combined"):
        assert vrf[est] > 0.5 * vals["vrf"][est], (est, vrf[est])     # the VRF does not depend on n_paths
    z = (np.asarray(lad.price, float) - vals["bs"]) / np.asarray(lad.stderr, float)
    assert np.all(np.abs(z) < bonferroni_z(len(lad.estimators), 0.01)), dict(zip(lad.estimators, z))
