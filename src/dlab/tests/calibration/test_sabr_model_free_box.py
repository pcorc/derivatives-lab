"""``dlab.calibration.sabr.sabr_model`` free-mode α box without a forward (review R1-SS-02).

``sabr_model(beta, mode="free", sigma_atm=...)`` has no forward argument (frozen §6.1 signature), so its α box is
[1e-3·min σ_ATM, 10·max σ_ATM], the SB9 box only for β = 1 (F^{1−β} = 1). For β < 1 and F far from 1 the true
α = σ_ATM·F^{1−β} lies outside that box and a direct harness fit would pin α at the bound. The spec's seed sees the
slice forward: it must warn (naming alpha and the F-scaled value) instead of letting a pinned fit pass as
"converged". ``fit_smile`` builds the F-scaled box itself and recovers the truth.

Expected values: α_center = σ_ATM·F^{1−β} computed in the test from the oracle S3 ATM vol; quotes from the oracle
Hagan formula (``_p7_oracle.sabr``); truth known by construction.

Sources: Phase 7 contract §0.3 SB9, §6.1; review finding R1-SS-02.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.calibration import sabr as cs
from dlab.calibration.least_squares import CalibrationProblem, QuoteSet, calibrate
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O

F, TAU = 100.0, 0.5
TRUTH = {"alpha": 20.0, "beta": 0.0, "rho": -0.3, "nu": 0.6}
K = F * np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])


def _quotes(truth=TRUTH):
    iv = np.array([O.hagan_vol(k, F, TAU, **truth) for k in K], float)
    return QuoteSet.from_arrays(tau=np.full(K.size, TAU), K=K, F=np.full(K.size, F), DF=np.ones(K.size),
                                right=np.where(K < F, "put", "call"), iv=iv, S=F, weights="unit")


def test_direct_free_mode_beta0_warns_that_the_alpha_box_excludes_the_forward_scaled_alpha():
    s_atm = float(O.hagan_atm_vol(F, TAU, **TRUTH))
    center = s_atm * F ** (1.0 - TRUTH["beta"])
    spec = cs.sabr_model(beta=0.0, mode="free", sigma_atm=s_atm)
    lo, hi = spec.bounds["alpha"]
    assert not lo <= center <= hi                      # test design: the forward-free box misses alpha
    with pytest.warns(UserWarning, match="alpha") as rec:
        calibrate(CalibrationProblem(quotes=_quotes(), model=spec), scope="per_slice", n_starts=0)
    msgs = [str(w.message) for w in rec if "sigma_ATM" in str(w.message)]
    assert msgs and any(f"{center:.6g}" in m for m in msgs), msgs


def test_direct_free_mode_with_an_overriding_box_recovers_the_truth():
    s_atm = float(O.hagan_atm_vol(F, TAU, **TRUTH))
    center = s_atm * F ** (1.0 - TRUTH["beta"])
    spec = cs.sabr_model(beta=0.0, mode="free", sigma_atm=s_atm)
    prob = CalibrationProblem(quotes=_quotes(), model=spec, bounds={"alpha": (1e-3 * center, 10.0 * center)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)    # the spec cannot see the override (documented)
        res = calibrate(prob, scope="per_slice", n_starts=0)
    p = res.results[0].params
    assert_close([p["alpha"], p["rho"], p["nu"]], [TRUTH["alpha"], TRUTH["rho"], TRUTH["nu"]], rtol=1e-8,
                 label="direct fit with the F-scaled box")


def test_direct_free_mode_beta1_box_contains_alpha_and_does_not_warn():
    truth = {"alpha": 0.2, "beta": 1.0, "rho": -0.3, "nu": 0.6}
    s_atm = float(O.hagan_atm_vol(F, TAU, **truth))
    spec = cs.sabr_model(beta=1.0, mode="free", sigma_atm=s_atm)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = calibrate(CalibrationProblem(quotes=_quotes(truth), model=spec), scope="per_slice", n_starts=0)
    assert_close(res.results[0].params["alpha"], 0.2, rtol=1e-8, label="alpha beta 1")


def test_fit_smile_beta0_uses_the_forward_scaled_box_and_recovers_the_truth():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # density / identifiability warnings are not the point
        fit = cs.fit_smile(_quotes(), beta=0.0, mode="free", n_starts=0, density=False)
    p = fit.params[0]
    assert_close([p.alpha, p.rho, p.nu], [TRUTH["alpha"], TRUTH["rho"], TRUTH["nu"]], rtol=1e-8,
                 label="fit_smile beta 0")
    lo, hi = fit.diagnostics["alpha_bounds"]
    assert lo < TRUTH["alpha"] < hi and math.isfinite(hi)
