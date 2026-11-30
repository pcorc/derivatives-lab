"""``statarb.factors.factor_residuals`` (Phase 8 contract §0.3 SA2, §6.1, §6.2 SA-G6).

Goldens: the oracle ``factor_residuals`` (numpy lstsq), ``scipy.linalg.lstsq`` in the test, the identity "the
cumulative residual at the window end is 0 with an intercept" (atol 1e-12·sd(R)), and the principal-angle cosines
between span(B/σ) and the PCA subspace (≥ 0.99; stored 0.99867, 0.99692, 0.99577). Wiring: the regression is one
``econometrics.ols_multi`` call.

Sources: Phase 8 interface contract §0.3 SA2, §6.1, §6.2 SA-G6, SA-G17.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from dlab.statarb.factors import FactorResiduals, corr_pca, eigenportfolios, factor_residuals, factor_returns
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


@pytest.fixture(scope="module")
def planted77():
    R, B, _ = O.planted_factor_returns(500, 100, 3, 0.6, 77)
    p = corr_pca(R)
    F = np.asarray(factor_returns(R, eigenportfolios(p, 3)))
    return R, B, p, F


def test_sa_g6_residual_identities(planted77):
    R, B, p, F = planted77
    fr = factor_residuals(R, F)
    assert isinstance(fr, FactorResiduals) and fr.measure == "P"
    X_T = np.cumsum(np.asarray(fr.resid), axis=0)[-1]
    assert_close(X_T, 0.0, atol=1e-12 * float(R.std()), label="cumulative residual at window end")
    cos = O.principal_angle_cosines(B / np.asarray(p.sd)[:, None], np.asarray(p.eigenvectors)[:, :3])
    assert np.all(cos >= 0.99)
    assert_close(cos, O.GOLDENS["SA-G6"].values["cosines"], rtol=1e-10, label="stored cosines")


def test_equals_the_lstsq_oracles(planted77):
    R, _, _, F = planted77
    fr = factor_residuals(R, F)
    ref = O.factor_residuals(R, F)
    Z = np.column_stack([np.ones(R.shape[0]), F])
    coef = linalg.lstsq(Z, R)[0]
    assert_close(fr.alpha, ref["alpha"], rtol=1e-9, atol=1e-13, label="alpha vs oracle")
    assert_close(fr.beta, ref["beta"], rtol=1e-9, atol=1e-12, label="beta vs oracle")
    assert_close(fr.beta, coef[1:], rtol=1e-9, atol=1e-12, label="beta vs scipy")
    assert_close(fr.resid, ref["resid"], atol=1e-12 * float(np.max(np.abs(R))), label="resid")
    assert_close(fr.r2, ref["r2"], rtol=1e-12)
    assert fr.alpha.shape == (100,) and fr.beta.shape == (3, 100) and fr.resid.shape == (500, 100)


def test_wiring_one_ols_multi_call(planted77, monkeypatch):
    from dlab.econometrics import regression as R_

    calls = []
    real = R_.ols_multi

    def spy(*a, **k):
        calls.append(k)
        return real(*a, **k)

    monkeypatch.setattr(R_, "ols_multi", spy)
    R, _, _, F = planted77
    fr = factor_residuals(R, F)
    assert len(calls) == 1 and calls[0].get("add_constant") is True
    ref = real(R, F, add_constant=True)
    np.testing.assert_array_equal(np.asarray(fr.resid), np.asarray(ref.resid))


def test_one_dimensional_inputs_and_policy():
    r, f = O.al_window_fixture()
    fr = factor_residuals(r, f)
    assert fr.alpha.shape == (1,) and fr.beta.shape == (1, 1) and fr.resid.shape == (60, 1)
    with pytest.raises(ValueError, match="R"):
        factor_residuals(np.where(r > 0.01, np.nan, r), f)
    with pytest.raises(ValueError, match="F"):
        factor_residuals(r, np.where(f > 0.01, np.inf, f))
    with pytest.raises(ValueError, match="one row per row"):
        factor_residuals(r, f[:-1])
    with pytest.raises(ValueError, match="rank-deficient"):
        factor_residuals(r, np.column_stack([f, f]))
