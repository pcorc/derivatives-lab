"""Feller handling of Heston fits (contract §5.2 row "Feller-violating truth (FT6)"; HP §3.1, §7 C3; HE3).

Truth κ 1.5, θ .06, ξ .8, ρ −.5, v0 .03 (Feller margin 2κθ − ξ² = −0.46), noise-free oracle quotes
(``_p7_oracle.calib`` Lewis + bisection). The fit is never constrained: it recovers the truth and emits
exactly one ``FellerWarning`` (``feller_ok`` False, no NaN). A per-slice fit whose every slice violates
Feller emits one warning listing every τ. A Feller-satisfying fit emits none."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.calibration.heston import fit_heston
from dlab.calibration.least_squares import IdentifiabilityWarning
from dlab.models.heston import FellerWarning
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_heston_fit_joint import NAMES, NEAR, heston_quotes, start_from

VIOL = np.array(oc.HESTON_FELLER_VIOLATING)


def _feller_warnings(rec):
    return [w for w in rec if isinstance(w.message, FellerWarning)]


def _vec(p):
    return np.array([getattr(p, n) for n in NAMES])


def test_feller_violating_truth_two_slices():
    q = heston_quotes(oc.design_heston((0.25, 1.0)), truth=VIOL)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit = fit_heston(q, x0=start_from(VIOL, NEAR), n_starts=0)
    assert len(_feller_warnings(rec)) == 1
    assert fit.feller_ok is False
    assert_close(fit.feller_margin, 2 * 1.5 * 0.06 - 0.64, rtol=1e-6)
    assert_close(_vec(fit.params), VIOL, rtol=1e-6)
    assert np.isfinite(fit.result.model_iv).all() and np.isfinite(fit.result.x).all()
    assert fit.params.feller_ok is False


@pytest.mark.slow
def test_feller_violating_truth_five_slices_lhs():
    """5 slices from the model seed + 5 LHS starts (about 8–15 s): best start recovers the truth."""
    q = heston_quotes(oc.design_heston(), truth=VIOL)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit = fit_heston(q, n_starts=5, seed=0)
    assert len(_feller_warnings(rec)) == 1
    assert fit.feller_ok is False
    assert_close(_vec(fit.params), VIOL, rtol=1e-6)


def test_per_slice_feller_warning_lists_every_tau():
    """κ, θ fixed at the truth; ξ .8 on every slice -> one FellerWarning naming both τ."""
    q = heston_quotes(oc.design_heston((0.25, 1.0)), truth=VIOL)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit = fit_heston(q, scope="per_slice", fixed={"kappa": 1.5, "theta": 0.06}, x0=start_from(VIOL),
                         n_starts=0)
    fw = _feller_warnings(rec)
    assert len(fw) == 1
    text = str(fw[0].message)
    assert "0.25" in text and "1.0" in text
    assert fit.diagnostics["feller_violating_taus"] == [0.25, 1.0]
    assert not fit.feller_ok.any()
    assert_close(fit.feller_margin, [0.18 - sp.xi**2 for sp in fit.slice_params], rtol=1e-12)
    for sp in fit.slice_params:
        assert_close([sp.xi, sp.rho, sp.v0], VIOL[2:], rtol=1e-6)


def test_feller_satisfying_fit_emits_no_feller_warning():
    """κ 2, θ .04, ξ .3, ρ −.6, v0 .035 (margin 0.07): no FellerWarning, feller_ok True."""
    truth = (2.0, 0.04, 0.3, -0.6, 0.035)
    q = heston_quotes(oc.design_heston((0.25, 1.0)), truth=truth)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        fit = fit_heston(q, x0=start_from(truth, NEAR), n_starts=0)
    assert _feller_warnings(rec) == []
    assert fit.feller_ok is True and fit.feller_margin > 0.0
    assert "feller_violated" not in fit.warnings
    assert_close(_vec(fit.params), truth, rtol=1e-6)
