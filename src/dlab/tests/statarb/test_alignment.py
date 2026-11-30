"""``statarb.factors.align_eigenvectors`` (Phase 8 contract §6.1, §6.2 SA-G5).

Goldens: exact. V_new = V[:, perm]·signs with perm (2, 0, 1) and signs (−1, 1, −1) (SA-G5 setup) is matched back:
order (1, 2, 0), perm = argsort(order) = (2, 0, 1), the applied signs signs[order] = (1, −1, −1), the aligned vectors
equal V (atol 1e-15); the same window has overlaps 1. On noisy vectors the assignment equals the brute-force best
permutation and the oracle (``_p8_oracle.statarb.align_eigenvectors``).

Sources: Phase 8 interface contract §6.1, §6.2 SA-G5; scipy.optimize.linear_sum_assignment.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from dlab.statarb.factors import Alignment, align_eigenvectors, corr_pca
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


def test_sa_g5_recovers_permutation_and_signs():
    V = np.asarray(corr_pca(O.planted_factor_returns(500, 100, 3, 0.6, 77)[0]).eigenvectors)[:, :3]
    s = O.GOLDENS["SA-G5"].setup
    v = O.GOLDENS["SA-G5"].values
    perm, sg = np.array(s["perm"]), np.array(s["signs"])
    a = align_eigenvectors(V, V[:, perm] * sg)
    assert isinstance(a, Alignment) and a.measure == "P"
    assert tuple(int(i) for i in a.order) == v["order"]
    assert tuple(int(i) for i in a.perm) == v["perm"] == tuple(perm)
    assert_close(a.signs, v["aligned_signs"], rtol=1e-15)
    assert_close(a.signs, sg[np.asarray(a.order)], rtol=1e-15)
    assert_close(a.vectors, V, atol=1e-15, label="aligned == previous")
    same = align_eigenvectors(V, V)
    # same window: overlap_j = v_j · v_j = ‖v_j‖² exactly, and ‖v_j‖² = 1 to the rounding of the SVD (a few eps)
    assert_close(same.overlaps, np.einsum("ij,ij->j", V, V), atol=1e-15, label="overlap = |v|^2")
    assert_close(same.overlaps, 1.0, atol=16 * np.finfo(float).eps, label="overlaps 1")
    assert tuple(int(i) for i in same.order) == (0, 1, 2)


def test_noisy_vectors_match_brute_force_and_oracle():
    rng = np.random.default_rng(31)
    Vp, _ = np.linalg.qr(rng.standard_normal((20, 4)))
    Vn, _ = np.linalg.qr(Vp[:, [3, 1, 0, 2]] * np.array([1, -1, -1, 1]) + 0.05 * rng.standard_normal((20, 4)))
    M = np.abs(Vp.T @ Vn)
    best = max(itertools.permutations(range(4)), key=lambda p: sum(M[j, p[j]] for j in range(4)))
    a = align_eigenvectors(Vp, Vn)
    ref = O.align_eigenvectors(Vp, Vn)
    assert tuple(int(i) for i in a.order) == best == tuple(int(i) for i in ref["order"])
    assert_close(a.vectors, ref["aligned"], rtol=1e-15, atol=1e-15)
    assert_close(a.overlaps, ref["overlaps"], rtol=1e-15)
    assert np.all(np.einsum("ij,ij->j", Vp, np.asarray(a.vectors)) > 0.0)
    assert not a.order.flags.writeable


def test_input_policy():
    V = np.eye(4)[:, :2]
    with pytest.raises(ValueError, match="one shape"):
        align_eigenvectors(V, np.eye(4)[:, :3])
    with pytest.raises(ValueError, match="V_new"):
        align_eigenvectors(V, np.where(V > 0.5, np.nan, V))
    with pytest.raises(ValueError, match="V_prev"):
        align_eigenvectors(V > 0.5, V)
