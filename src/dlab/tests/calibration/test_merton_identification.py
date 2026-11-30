"""Merton identification (contract §5.2 rows FT-G7, "jump-free smile (FT2)" and the CH5 zero-column case
through the adapter's spec; ERRATA MS-33, MS-34).

FT-G7: ``identifiability(..., noise_sd=1e-4)`` with unit weights on Set A at the truth (σ .15, λ .5, μ_J
−.10, δ .15), joint and per single slice, compared with the independent ``_p7_oracle.calib``
``merton_identifiability`` (Merton series + bisection IVs, the readers' central differences): SEs rtol
1e-3, cond_n rtol 1e-2 (documentation values joint 38.04, slices 23.28 / 71.10 / 328.93; Revision 2), so
only the τ 1 slice is weakly identified."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import (COND_WARN, CalibrationProblem, IdentifiabilityWarning, calibrate,
                                            identifiability)
from dlab.calibration.merton import fit_merton, merton_model, merton_start
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_harness_merton import quotes_from

NAMES = oc.MERTON_NAMES
TRUTH = dict(zip(NAMES, oc.MERTON_SET_A))


def _problem(taus):
    d = oc.design_set_a(taus)
    q = quotes_from(d, oc.merton_quotes(oc.MERTON_SET_A, d).iv, "unit")
    return CalibrationProblem(quotes=q, model=merton_model())


@pytest.mark.parametrize("taus", [(0.25, 0.5, 1.0), (0.25,), (0.5,), (1.0,)])
def test_ftg7_merton_identification(taus):
    rep = identifiability(_problem(taus), TRUTH, noise_sd=1e-4)
    ref = oc.merton_identifiability(taus)
    assert rep.free == NAMES and rep.measure == "Q-model:merton"
    assert_close([rep.se[n] for n in NAMES], ref["se"], rtol=1e-3)
    assert_close(rep.cond_n, ref["cond_n"], rtol=1e-2)
    assert rep.unidentified == ()
    weak = rep.cond_n > COND_WARN
    assert weak == (taus == (1.0,)), (taus, rep.cond_n)
    assert rep.weakly_identified == weak or any(rep.se[n] / abs(TRUTH[n]) > 1 for n in NAMES)


def test_ftg7_documented_values():
    """The oracle reproduces the Revision 2 documentation values (cond_n 38.04 / 23.28 / 71.10 / 328.93)."""
    got = [oc.merton_identifiability(t)["cond_n"] for t in ((0.25, 0.5, 1.0), (0.25,), (0.5,), (1.0,))]
    assert_close(got, [38.04, 23.28, 71.10, 328.93], rtol=1e-3)


def test_ft2_flat_smile_fit_is_weakly_identified():
    """FT2: a flat BS smile (IV .2; τ .25 / .5 / 1; K/F .8 … 1.2) fitted with ``fit_merton`` from the
    variance-matched start (``n_starts=0``): |σ̂ − .2| ≤ 1e-4, jump variance λ̂(μ̂² + δ̂²) ≤ 1e-4, one
    IdentifiabilityWarning, ``identified`` False. λ̂ itself is not asserted (it stays interior)."""
    d = oc.design_flat()
    q = quotes_from(d, oc.flat_quotes(d, 0.2).iv, "vega", asof="2026-01-02T21:00:00Z")
    st = merton_start(q)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit = fit_merton(q, x0={n: st[n] for n in NAMES}, n_starts=0)
    idw = [w for w in rec if isinstance(w.message, IdentifiabilityWarning)]
    assert len(idw) == 1
    p = fit.params
    assert abs(p["sigma"] - 0.2) <= 1e-4
    assert p["lam"] * (p["mu_j"] ** 2 + p["delta"] ** 2) <= 1e-4
    assert fit.identified is False
    assert fit.result.cond_n > COND_WARN or fit.result.rel_se_gt1


def test_ch5_lambda_fixed_at_zero_zero_columns_through_the_adapter_spec():
    """λ fixed at 0 (through the harness; ``fit_merton`` has no ``fixed``): the μ_J and δ Jacobian columns
    are exactly zero -> ``unidentified`` == ("mu_j", "delta"), their SEs NaN, σ SE finite, one warning."""
    d = oc.design_flat()
    q = quotes_from(d, oc.flat_quotes(d, 0.2).iv, "vega")
    pr = CalibrationProblem(quotes=q, model=merton_model(), fixed={"lam": 0.0})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = calibrate(pr, scope="joint", x0={"sigma": 0.19, "mu_j": 0.0, "delta": 0.05}, n_starts=0)
    assert sum(isinstance(w.message, IdentifiabilityWarning) for w in rec) == 1
    assert res.unidentified == ("mu_j", "delta")
    assert np.isnan(res.se["mu_j"]) and np.isnan(res.se["delta"]) and np.isfinite(res.se["sigma"])
    assert res.identified is False and res.params["lam"] == 0.0
    assert abs(res.params["sigma"] - 0.2) <= 1e-8
