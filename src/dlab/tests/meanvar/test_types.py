"""MV-G1: ``MeanVarInputs`` validation, exact symmetrization, read-only fields and permutation invariance.

Contract §4.2 MV-G1 (rules; exact / 1e-15), MV2: non-finite, bools, shape mismatch, asymmetry > 1e-12·max|Σ| and
non-PSD (λ_min < −1e-12·max|λ|) raise naming the argument; ``align`` is a permutation by name and the downstream
results are permutation invariant. Goldens from ``_p8_oracle.meanvar`` (U4) and in-test numpy.

Sources: Phase 8 contract §0.3 MV1, MV2, §4.1, §4.2 MV-G1; catalog MK.C01; ERRATA MK-19.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dlab.meanvar.frontier import gmv
from dlab.meanvar.solvers import exact_frontier
from dlab.meanvar.types import STATUSES, FrontierPoint, MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


@pytest.fixture
def u4():
    mu, S = om.universe("U4")
    return MeanVarInputs.from_moments(mu, S, assets=("A", "B", "C", "D"))


def test_statuses_vocabulary_is_the_contract_tuple():
    assert STATUSES == ("converged", "polished", "retried", "failed", "endpoint")


def test_fields_are_read_only_copies_and_defaults(u4):
    mu, S = om.universe("U4")
    inp = MeanVarInputs(mu=mu, sigma=S)
    mu[0] = 99.0
    assert inp.mu[0] == pytest.approx(0.06, rel=1e-15)
    assert inp.assets == ("a0", "a1", "a2", "a3")
    for arr in (inp.mu, inp.sigma):
        with pytest.raises(ValueError):
            arr[0] = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        inp.mu = mu
    assert inp.n == 4 and inp.measure == "P" and inp.periodicity is None and inp.returns is None
    assert inp.__class__.__eq__ is object.__eq__          # eq=False


def test_diagnostics_report_eigen_conditioning(u4):
    ev = np.linalg.eigvalsh(om.corr_to_cov(om.U4_SD, om.U4_CORR))
    assert_close(u4.diagnostics["min_eig"], ev[0], rtol=1e-12)
    assert_close(u4.diagnostics["cond"], ev[-1] / ev[0], rtol=1e-10)
    assert u4.diagnostics["rank"] == 4 and u4.diagnostics["positive_definite"] is True
    assert u4.diagnostics["survivorship"] == "universe as supplied; survivorship not checked"


def test_symmetrization_is_exact_below_tolerance():
    mu, S = om.universe("U4")
    S2 = S.copy()
    S2[0, 1] += 1e-15
    inp = MeanVarInputs(mu=mu, sigma=S2)
    assert np.array_equal(inp.sigma, inp.sigma.T)
    assert_close(inp.sigma[0, 1], 0.5 * (S2[0, 1] + S2[1, 0]), rtol=1e-15)


@pytest.mark.parametrize("bad, field", [
    (lambda mu, S: (np.r_[mu[:-1], np.nan], S), "mu"),
    (lambda mu, S: (np.r_[mu[:-1], np.inf], S), "mu"),
    (lambda mu, S: (mu, np.where(np.eye(4) > 0, np.nan, S)), "sigma"),
    (lambda mu, S: (mu, np.where(np.eye(4) > 0, np.inf, S)), "sigma"),
    (lambda mu, S: ([True, False, True, False], S), "mu"),
    (lambda mu, S: (mu, S[:3, :3]), "sigma"),
    (lambda mu, S: (mu, S[:, :3]), "sigma"),
    (lambda mu, S: (mu.reshape(2, 2), S), "mu"),
    (lambda mu, S: (np.array([]), S), "mu"),
])
def test_constructor_rejects_invalid_arrays_naming_the_argument(bad, field):
    mu, S = om.universe("U4")
    m, s = bad(mu, S)
    with pytest.raises(ValueError, match=field):
        MeanVarInputs(mu=m, sigma=s)


def test_asymmetry_above_tolerance_raises_naming_sigma():
    mu, S = om.universe("U4")
    S2 = S.copy()
    S2[0, 1] += 1e-9
    with pytest.raises(ValueError, match="sigma must be symmetric"):
        MeanVarInputs(mu=mu, sigma=S2)


def test_non_psd_sigma_raises_naming_sigma_and_psd_repair():
    mu = np.array([0.05, 0.06, 0.07])
    S = np.array([[0.04, 0.05, 0.0], [0.05, 0.04, 0.0], [0.0, 0.0, 0.04]])     # eig .04 ± .05 → −0.01
    with pytest.raises(ValueError, match="sigma is not positive semi-definite.*psd_repair"):
        MeanVarInputs(mu=mu, sigma=S)
    with pytest.raises(ValueError, match="sigma is not positive semi-definite"):
        MeanVarInputs.from_moments(mu, S)


def test_rounding_level_negative_eigenvalue_is_accepted():
    v = np.array([0.2, -0.1, 0.15])
    inp = MeanVarInputs(mu=np.array([0.1, 0.05, 0.08]), sigma=np.outer(v, v))    # rank 1, λ_min ≈ −1e-18
    assert inp.diagnostics["rank"] == 1 and inp.diagnostics["cond"] == float("inf")


@pytest.mark.parametrize("assets", [("a", "b", "c"), ("a", "a", "b", "c"), ("a", "b", "c", ""), "abcd",
                                    ("a", "b", "c", 4)])
def test_assets_must_be_n_distinct_names(assets):
    mu, S = om.universe("U4")
    with pytest.raises(ValueError, match="assets"):
        MeanVarInputs(mu=mu, sigma=S, assets=assets)


def test_periodicity_and_returns_validation():
    mu, S = om.universe("U4")
    with pytest.raises(ValueError, match="periodicity"):
        MeanVarInputs(mu=mu, sigma=S, periodicity="")
    with pytest.raises(ValueError, match="returns"):
        MeanVarInputs(mu=mu, sigma=S, returns=np.zeros((5, 3)))
    with pytest.raises(ValueError, match="returns"):
        MeanVarInputs(mu=mu, sigma=S, returns=np.full((5, 4), np.nan))
    inp = MeanVarInputs(mu=mu, sigma=S, periodicity="annual")
    assert "annual" in inp.units["E"]


def test_align_is_an_exact_permutation_by_name(u4):
    order = ("C", "A", "D", "B")
    a = u4.align(order)
    idx = [2, 0, 3, 1]
    assert a.assets == order
    assert np.array_equal(a.mu, u4.mu[idx])
    assert np.array_equal(a.sigma, u4.sigma[np.ix_(idx, idx)])
    assert a.diagnostics["aligned_from"] == ("A", "B", "C", "D")
    back = a.align(("A", "B", "C", "D"))
    assert np.array_equal(back.mu, u4.mu) and np.array_equal(back.sigma, u4.sigma)


@pytest.mark.parametrize("assets", [("A", "B", "C"), ("A", "B", "C", "E"), ("A", "B", "C", "C")])
def test_align_rejects_non_permutations(u4, assets):
    with pytest.raises(ValueError, match="assets"):
        u4.align(assets)


def test_results_are_permutation_invariant_after_align(u4):
    order = ("D", "B", "A", "C")
    a = u4.align(order)
    idx = [3, 1, 0, 2]
    g, ga = gmv(u4), gmv(a)
    assert_close(ga.x, g.x[idx], atol=1e-13)
    assert_close(ga.V, g.V, rtol=1e-13)
    f, fa = exact_frontier(u4), exact_frontier(a)
    assert_close(fa.corners_E, f.corners_E, atol=1e-15)
    assert_close(fa.corners_x, f.corners_x[:, idx], atol=1e-13)


def test_align_permutes_the_returns_panel():
    R = np.random.default_rng(3).normal(0.0, 0.01, (30, 3))
    inp = MeanVarInputs.from_returns(R, assets=("x", "y", "z"))
    a = inp.align(("z", "x", "y"))
    assert np.array_equal(a.returns, inp.returns[:, [2, 0, 1]])


def test_corr_delegates_to_cov_to_corr(u4):
    assert_close(u4.corr(), np.array(om.U4_CORR), atol=1e-15)
    z = MeanVarInputs(mu=np.array([0.1, 0.2]), sigma=np.array([[0.0, 0.0], [0.0, 0.04]]))
    with pytest.raises(ValueError, match="positive diagonal"):
        z.corr()


def test_frontier_point_refuses_an_unknown_status():
    with pytest.raises(ValueError, match="status"):
        FrontierPoint(E_target=None, x=np.ones(2) / 2, E=0.1, V=0.01, sigma=0.1, support=(0, 1), status="OK",
                      kkt={}, efficient=True)
