"""``statarb.factors.eigenportfolios`` / ``factor_returns`` (Phase 8 contract §0.3 SA3, §6.1, §6.2 SA-G2).

Goldens: the oracle ``al_weights`` (Q = v/σ_i) and ``factor_returns_al`` (R Q); the AL identity F_AL − Y V = μ'Q,
a constant per factor (atol 1e-12), whose stored value on the planted panel (seed 77) under the sign rule is
``GOLDENS["SA-G2"].values["mu_Q_sign_rule"]`` (the contract's printed triple carries the reader's raw-SVD signs,
see the G0-statarb report). AL specifics are UNVERIFIED presets (SA3).

Sources: Phase 8 interface contract §0.3 SA3, §6.1, §6.2 SA-G2, SA-G18; SPEC_DERIVATIVES_LAB §3.11.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.statarb.factors import Eigenportfolios, corr_pca, eigenportfolios, factor_returns
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


@pytest.fixture(scope="module")
def planted77():
    R = O.planted_factor_returns(500, 100, 3, 0.6, 77)[0]
    return R, corr_pca(R), O.corr_pca(R)


def test_al_weights_equal_the_oracle(planted77):
    R, p, ref = planted77
    ep = eigenportfolios(p, 3)
    assert isinstance(ep, Eigenportfolios) and ep.preset == "al2010_unverified" and ep.k == 3
    Q_ref = O.al_weights(ref["vectors"][:, :3], ref["sd"])
    assert_close(np.asarray(ep.weights), Q_ref, rtol=1e-10, atol=1e-12, label="Q = v/σ")
    assert_close(np.asarray(ep.vectors), ref["vectors"][:, :3], atol=1e-12)
    assert "UNVERIFIED" in ep.diagnostics["preset_note"]
    assert ep.measure == "P"


def test_sa_g2_al_offset_is_mu_q(planted77):
    R, p, ref = planted77
    ep = eigenportfolios(p, 3)
    F_al = np.asarray(factor_returns(R, ep))
    F_std = np.asarray(factor_returns(R, ep, standardized=True))
    assert_close(F_al, O.factor_returns_al(R, O.al_weights(ref["vectors"][:, :3], ref["sd"])), rtol=1e-10,
                 atol=1e-12, label="F = R Q vs oracle")
    assert_close(F_std, ref["Y"] @ ref["vectors"][:, :3], rtol=1e-10, atol=1e-12, label="Y V vs oracle")
    D = F_al - F_std
    assert_close(np.ptp(D, axis=0), 0.0, atol=1e-12, label="constant per factor")
    muQ = np.asarray(ep.mean) @ np.asarray(ep.weights)
    assert_close(D[0], muQ, atol=1e-12, label="= μ'Q")
    assert_close(muQ, O.GOLDENS["SA-G2"].values["mu_Q_sign_rule"], rtol=1e-10, label="stored μ'Q (sign rule)")


def test_eigenvector_preset_and_columns():
    R = O.pure_noise(60, 8, 2)
    Rn = R.copy()
    Rn[3, 5] = np.nan
    p = corr_pca(Rn, missing="exclude_names")
    ep = eigenportfolios(p, 2, weights="eigenvector")
    assert_close(np.asarray(ep.weights), np.asarray(p.eigenvectors)[:, :2], rtol=1e-15)
    assert ep.columns == (0, 1, 2, 3, 4, 6, 7)
    F = np.asarray(factor_returns(R, ep))
    assert F.shape == (60, 2)
    assert_close(F, R[:, list(ep.columns)] @ np.asarray(ep.weights), rtol=1e-13, atol=1e-15)
    assert not np.asarray(factor_returns(R, ep)).flags.writeable


def test_input_policy(planted77):
    R, p, _ = planted77
    for k in (0, 101, 2.0, True):
        with pytest.raises(ValueError, match="k"):
            eigenportfolios(p, k)
    with pytest.raises(ValueError, match="weights"):
        eigenportfolios(p, 2, weights="al2010")
    with pytest.raises(ValueError, match="pca"):
        eigenportfolios(np.ones((3, 3)), 2)
    ep = eigenportfolios(p, 2)
    with pytest.raises(ValueError, match="R"):
        factor_returns(np.where(R > 3.0, np.inf, R), ep)
    with pytest.raises(ValueError, match="standardized"):
        factor_returns(R, ep, standardized=1)
    with pytest.raises(ValueError, match="ep"):
        factor_returns(R, p)
    small = O.pure_noise(5, 20, 1)
    ps = corr_pca(small)
    eigenportfolios(ps, 4)
    with pytest.raises(ValueError, match=r"min\(N, T - 1\) = 4"):
        eigenportfolios(ps, 5)
