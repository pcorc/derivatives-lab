"""Bug #15 through the quote design (contract §5.2 rows FT-G5 and FT-G4; FT7; ERRATA MS-34, MS-33).

The lesson of bug #15 (CodeArmo Merton: a single-expiry, ITM-heavy price-space calibration gives a poor
σ*) is a property of the **quote design**, not of the residual space: under iid price noise unweighted
price-space least squares is the efficient estimator for its own design (MS-34).

* FT-G5 (deterministic): sandwich SE(σ) under declared iid noise (``identifiability(..., noise_sd=,
  noise_space=)`` on the adapter's ``merton_model()`` spec at Set A, σ .15, λ .5, μ_J −.10, δ .15):
  single expiry T .25 calls K 60..105 step 5 fitted in price space with unit weights vs the 27
  multi-expiry OTM Set A quotes in IV space with vega weights. Price noise 0.05/√12: 0.0062 vs 0.0028;
  1-vol-point IV noise: 0.0637 vs 0.0180 (ratios ≥ 2); IV space with vega weights on the single-expiry
  quotes: 0.0085 / 0.0520. References: ``_p7_oracle.calib.bug15_sandwich`` (own Merton series, own
  bisection IVs, dIV/dθ = (dP/dθ)/vega), SE rtol 1e-2.
* FT-G4 (seeded, ``slow``): Merton truth σ .15, λ .6, μ_J −.12, δ .10; 25 seeds 20000..20024; quote noise
  U(−1, 1)·0.5·max(.05, .02P) (``bug15_seeded_quotes``); x0 (0.3, 1.0, 0.0, 0.2), ``n_starts=0``: rms σ
  error, price space / one expiry / calls K 50..105 / unit weights, > 1.5 × the IV-space vega-weighted
  three-expiry OTM rms (MS-34: .0162 vs .0056), and IV space on the single-expiry ITM data does not fix it
  (rms ≥ 0.8 × the price-space rms; .0154 vs .0162). No "|Δσ| > 0.05" assertion (not reproduced).
  Deviation from the oracle loop: the harness builds every ``QuoteSet`` from market IVs, so a noisy
  single-expiry price whose IV leaves the no-arbitrage band is dropped (counted) in the price-space fit
  too, where the oracle keeps it."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import CalibrationProblem, IdentifiabilityWarning, identifiability
from dlab.calibration.merton import fit_merton, merton_model
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_harness_merton import ASOF, quotes_from

NAMES = oc.MERTON_NAMES
SET_A = dict(zip(NAMES, oc.MERTON_SET_A))
TICK_SD = 0.05 / math.sqrt(12.0)
IV_SD = 0.01


@pytest.fixture(scope="module")
def ref():
    return oc.bug15_sandwich()


def _problem(design, weights, space):
    q = quotes_from(design, oc.merton_quotes(oc.MERTON_SET_A, design).iv, weights)
    return CalibrationProblem(quotes=q, model=merton_model(), space=space)


def _se(design, weights, space, noise_space, sd):
    rep = identifiability(_problem(design, weights, space), SET_A, noise_sd=sd, noise_space=noise_space)
    return np.array([rep.se[n] for n in NAMES])


@pytest.mark.parametrize("noise,sd", [("price", TICK_SD), ("iv", IV_SD)])
def test_ftg5_design_not_space(ref, noise, sd):
    single = _se(oc.design_bug15_single(), "unit", "price", noise, sd)
    multi = _se(oc.design_set_a(), "vega", "iv", noise, sd)
    assert_close(single, ref[("single", "price_unit", noise)], rtol=1e-2)
    assert_close(multi, ref[("multi", "iv_vega", noise)], rtol=1e-2)
    assert single[0] / multi[0] >= 2.0, (noise, single[0], multi[0])


@pytest.mark.parametrize("noise,sd", [("price", TICK_SD), ("iv", IV_SD)])
def test_ftg5_iv_space_on_the_single_expiry_design_does_not_fix_it(ref, noise, sd):
    """IV space with vega weights on the single-expiry ITM quotes: SE(σ) 0.0085 / 0.0520, still ≥ 2× the
    multi-expiry OTM design."""
    single_iv = _se(oc.design_bug15_single(), "vega", "iv", noise, sd)
    multi = _se(oc.design_set_a(), "vega", "iv", noise, sd)
    assert_close(single_iv, ref[("single", "iv_vega", noise)], rtol=1e-2)
    assert single_iv[0] / multi[0] >= 2.0


def test_ftg5_documented_values(ref):
    """The oracle reproduces the MS-34 documentation numbers (SE(σ) to 2 significant digits)."""
    got = [ref[("single", "price_unit", "price")][0], ref[("multi", "iv_vega", "price")][0],
           ref[("single", "price_unit", "iv")][0], ref[("multi", "iv_vega", "iv")][0],
           ref[("single", "iv_vega", "price")][0], ref[("single", "iv_vega", "iv")][0]]
    assert_close(got, [0.0062, 0.0028, 0.0637, 0.0180, 0.0085, 0.0520], rtol=2e-2)


def _oracle_price_fit_sigma(design, prices) -> float:
    """σ̂ of the oracle's price-space unit-weight fit (own Merton series, CH3 keywords) from the FT-G4 x0."""
    rf = oc.residual_function(lambda x: oc.merton_quotes(tuple(x), design).price, prices,
                              oc.unit_weights(design.n), "price")
    return float(oc.fit_reference(rf, oc.FTG4_START, oc.MERTON_LB, oc.MERTON_UB)["x"][0])


@pytest.mark.slow
def test_ftg4_seeded_rms_study():
    """25 seeds × 3 one-start dlab Merton fits + 2 × 25 oracle price-space fits (about 40–70 s).

    Measured (numpy 2.5.5 / scipy 1.18.1): 77 of the 300 noisy single-expiry quotes have no IV (price
    outside the no-arbitrage band) and are dropped by the ``QuoteSet``; dlab price space on the remaining
    quotes rms σ .0198 (oracle on the same quotes .0198), IV space single expiry .0154, IV space three
    expiries OTM .0056; the oracle's price-space fit on all 300 quotes (the contract's design) .0162."""
    x0 = dict(zip(NAMES, oc.FTG4_START))
    truth = np.array(oc.MERTON_CHG1)
    err = {"price_1exp": [], "iv_1exp": [], "iv_3exp": [], "oracle_price_all": [], "oracle_price_kept": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        for s in range(20000, 20025):
            qd = oc.bug15_seeded_quotes(s)
            d1 = qd["single"]
            ok = np.isfinite(qd["iv_single"])
            q1u = quotes_from(d1, qd["iv_single"], "unit", asof=ASOF)
            assert q1u.diagnostics["dropped_quote_counts"]["nan_iv"] == int((~ok).sum())
            q1v = quotes_from(d1, qd["iv_single"], "vega", asof=ASOF)
            q3v = quotes_from(qd["multi"], qd["iv_multi"], "vega", asof=ASOF)
            for key, q, space in (("price_1exp", q1u, "price"), ("iv_1exp", q1v, "iv"), ("iv_3exp", q3v, "iv")):
                fit = fit_merton(q, x0=x0, n_starts=0, space=space)
                err[key].append(fit.params["sigma"] - truth[0])
            err["oracle_price_all"].append(_oracle_price_fit_sigma(d1, qd["price_single"]) - truth[0])
            err["oracle_price_kept"].append(_oracle_price_fit_sigma(d1.select(ok), qd["price_single"][ok])
                                            - truth[0])
    rms = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in err.items()}
    # wiring: dlab's price-space fit equals the oracle's on the same (kept) quotes. Per seed only to 1e-4:
    # the weakly identified single-expiry fits stop in flat valleys where the two optimizers' stopping
    # points differ by up to 1e-5 in σ (dlab's market price is the Black round trip of the market IV)
    assert_close(err["price_1exp"], err["oracle_price_kept"], atol=1e-4)
    assert_close(rms["price_1exp"], rms["oracle_price_kept"], rtol=1e-2)
    # MS-34 row 1: the single-expiry ITM design is worse than the multi-expiry OTM design
    assert rms["price_1exp"] > 1.5 * rms["iv_3exp"], rms
    assert rms["oracle_price_all"] > 1.5 * rms["iv_3exp"], rms
    # MS-34 row 2: IV space on the single-expiry ITM data does not fix it (vs the full-design price fit)
    assert rms["iv_1exp"] >= 0.8 * rms["oracle_price_all"], rms
