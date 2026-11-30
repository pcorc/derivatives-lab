"""``statarb.factors.corr_pca`` (Phase 8 contract §6.1, §6.2 SA-G1; catalog MS.C31).

Goldens: ``_p8_oracle.statarb.corr_pca`` (SVD of Y/√(T − 1)) and ``corr_eigh`` (``eigh(np.corrcoef)``, an
independent route), on the planted 3-factor panel (N 100, T 500, seed 77): trace C = Σλ = N; SVD λ = eigh λ
(rtol 1e-12 / atol 1e-12·λ1); var(Y v_j) = λ_j with zero cross-covariance; the sign rule (sum of weights > 0).
Plus ``missing="exclude_names"``, the zero-variance refusal, T < N spectra and the survivorship record.

Sources: Phase 8 interface contract §0.3 SA4, §0.5 point-in-time (5), §6.1, §6.2 SA-G1; SPEC_DERIVATIVES_LAB §3.11;
ERRATA MS-40.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.statarb.factors import SIGN_RULE, CorrPCA, corr_pca
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


@pytest.fixture(scope="module")
def planted77():
    R, B, F = O.planted_factor_returns(500, 100, 3, 0.6, 77)
    return R, corr_pca(R), O.corr_pca(R)


def test_sa_g1_identities(planted77):
    R, p, ref = planted77
    lam, V = np.asarray(p.eigenvalues), np.asarray(p.eigenvectors)
    assert isinstance(p, CorrPCA) and lam.shape == (100,) and V.shape == (100, 100)
    assert np.all(np.diff(lam) <= 0.0)
    assert_close(lam.sum(), 100.0, rtol=1e-12, label="trace C = N")
    w, Ve = O.corr_eigh(R)
    assert_close(lam, w, atol=1e-12 * lam[0], label="SVD λ vs eigh(corrcoef)")
    assert_close(lam, ref["eigenvalues"], rtol=1e-12, atol=1e-12 * lam[0], label="vs oracle SVD")
    assert_close(np.abs(V[:, :10].T @ Ve[:, :10]), np.eye(10), atol=1e-9, label="top-10 vectors")
    assert_close(V[:, :5], ref["vectors"][:, :5], atol=1e-10, label="same sign-ruled vectors")
    Y = (R - np.asarray(p.mean)) / np.asarray(p.sd)
    S = Y @ V[:, :3]
    C = (S - S.mean(axis=0)).T @ (S - S.mean(axis=0)) / (R.shape[0] - 1)
    assert_close(np.diag(C), lam[:3], rtol=1e-12, label="var(Y v_j) = λ_j")
    assert_close(C - np.diag(np.diag(C)), 0.0, atol=1e-12 * lam[0], label="zero cross-covariance")
    assert np.all(V.sum(axis=0) > 0.0) and p.sign_rule == SIGN_RULE
    assert_close(lam[:3], O.GOLDENS["SA-G1"].values["lambda_top3"], rtol=1e-11, label="stored λ1..3")
    assert_close(np.asarray(p.mean), R.mean(axis=0), rtol=1e-12, atol=1e-15)
    assert_close(np.asarray(p.sd), R.std(axis=0, ddof=1), rtol=1e-12)


def test_fields_labels_and_survivorship(planted77):
    _, p, _ = planted77
    assert p.measure == "P" and p.n_obs == 500 and p.n_assets == 100
    assert p.columns == tuple(range(100)) and p.dropped == ()
    assert p.diagnostics["survivorship"] == "universe as supplied; survivorship not checked"
    for f in ("eigenvalues", "eigenvectors", "mean", "sd"):
        assert not getattr(p, f).flags.writeable and f in p.units
    assert_close(p.diagnostics["trace"], 100.0, rtol=1e-12)


def test_exclude_names_drops_and_records():
    R = O.pure_noise(80, 6, 3)
    Rn = R.copy()
    Rn[10, 2] = np.nan
    Rn[40, 4] = np.nan
    with pytest.raises(ValueError, match="R holds NaN.*exclude_names"):
        corr_pca(Rn)
    p = corr_pca(Rn, missing="exclude_names")
    assert p.dropped == (2, 4) and p.columns == (0, 1, 3, 5) and p.n_assets == 4
    w, _ = O.corr_eigh(R[:, [0, 1, 3, 5]])
    assert_close(np.asarray(p.eigenvalues), w, atol=1e-12 * w[0])


def test_t_less_than_n_gives_min_t_n_eigenvalues():
    R = O.pure_noise(10, 30, 4)
    p = corr_pca(R)
    assert np.asarray(p.eigenvalues).shape == (10,) and np.asarray(p.eigenvectors).shape == (30, 10)
    assert_close(np.asarray(p.eigenvalues).sum(), 30.0, rtol=1e-12)
    assert np.asarray(p.eigenvalues)[-1] < 1e-12 * 30           # rank T − 1 after centring
    assert_close(np.asarray(p.eigenvalues), O.corr_pca(R)["eigenvalues"], rtol=1e-10, atol=1e-12)


def test_zero_variance_column_raises_naming_it():
    R = O.pure_noise(50, 4, 1)
    R[:, 3] = 0.01
    with pytest.raises(ValueError, match="column 3 has zero variance"):
        corr_pca(R)


def test_sign_rule_matches_oracle_on_small_panel():
    R = O.pure_noise(40, 5, 1)
    p = corr_pca(R)
    ref = O.corr_pca(R)
    assert_close(np.asarray(p.eigenvectors), ref["vectors"], atol=1e-12)
    assert np.all(np.asarray(p.eigenvectors).sum(axis=0) > 0.0)
