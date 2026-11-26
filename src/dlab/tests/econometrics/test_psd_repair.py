"""``dlab.econometrics.covariance.psd_repair``: eigenvalue-clip PSD repair (Phase 6 contract §2.2, §2.4 row
"PSD repair"; gate G1).

Equations
    S ← (S + S')/2; S = V diag(λ) V' (eigh); λ ← max(λ, floor) (floor None → 0); C = V diag(λ) V'; optional
    rescale to a unit diagonal M = D^{-1/2} C D^{-1/2}, D = diag(C). ``policy="raise"`` raises when
    λmin < floor − tol; ``"clip_warn"`` clips and records a warning (in ``diagnostics`` only) under the same
    trigger; tol None → 1e-12·trace(S)/N, so rounding negatives (≈ −4e-33 after the unit-diagonal rescale) are
    clipped and counted but neither raise nor warn.

Goldens: G-PSD (``_p6_oracle.econ.fixture_psd``: A = [[1, .9, −.9], [.9, 1, .9], [−.9, .9, 1]], eigenvalues
(−0.8, 1.9, 1.9); the clip adds 0.8·vv', v = (1, −1, 1)/√3, so max |ΔA| = 0.8/3 and the unit-diagonal repair is
[[1, .5, −.5], [.5, 1, .5], [−.5, .5, 1]] with eigenvalues (0, 1.5, 1.5)), recomputed in each test with
``econ.psd_clip`` / ``econ.psd_needs_repair`` (and exact arithmetic for the closed forms), never from the code
under test. Tolerance atol 1e-14 (contract §2.4), scaled by the matrix size for the random cases.

Sources: Phase 6 contract §0.3 EC9, §0.5 (labels, dataclass rules), §2.2, §2.4; catalog MK.C02 (substrate);
AGENTS.md (no silent failure).
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from dlab.econometrics.covariance import PSD_POLICIES, PSDRepair, psd_repair
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ

A = econ.fixture_psd()
UNIT = np.array([[1.0, 0.5, -0.5], [0.5, 1.0, 0.5], [-0.5, 0.5, 1.0]])


def _quiet(fn, *args, **kw):
    """Call ``fn`` with every warning turned into an error (the repair warns in ``diagnostics`` only)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn(*args, **kw)


def _random_indefinite(N: int = 6, seed: int = 20261125) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    lam = np.linspace(-0.3, 2.0, N)
    return (Q * lam) @ Q.T


# --------------------------------------------------------------------------------------------- #
# G-PSD goldens
# --------------------------------------------------------------------------------------------- #
def test_policies_are_the_contract_pair():
    assert PSD_POLICIES == ("clip_warn", "raise")


def test_g_psd_clip_matches_the_oracle_and_the_closed_form():
    res = _quiet(psd_repair, A)
    o = econ.psd_clip(A)
    assert isinstance(res, PSDRepair)
    assert res.matrix.shape == (3, 3)
    assert_close(res.matrix, o["matrix"], atol=1e-14, rtol=0.0, label="clipped matrix vs oracle")
    v = np.array([1.0, -1.0, 1.0]) / math.sqrt(3.0)
    assert_close(res.matrix, A + 0.8 * np.outer(v, v), atol=1e-14, rtol=0.0, label="closed form A + 0.8 vv'")
    assert_close(res.min_eig, o["min_eig"], atol=1e-14, rtol=0.0, label="min_eig (before)")
    assert_close(res.min_eig, -0.8, atol=1e-14, rtol=0.0)
    assert_close(res.sum_clipped, o["sum_clipped"], atol=1e-14, rtol=0.0, label="sum_clipped")
    assert_close(res.sum_clipped, 0.8, atol=1e-14, rtol=0.0)
    assert_close(res.max_abs_change, o["max_abs_change"], atol=1e-14, rtol=0.0, label="max |dA|")
    assert_close(res.max_abs_change, 0.8 / 3.0, atol=1e-14, rtol=0.0)
    assert res.rank == 2 == o["rank"]
    assert math.isinf(res.cond)                       # the clipped matrix is singular (eigenvalue 0)
    assert_close(res.diagnostics["eigvals"], o["eigvals"], atol=1e-14, rtol=0.0)
    assert_close(res.diagnostics["final_eigvals"], [0.0, 1.9, 1.9], atol=1e-14, rtol=0.0)
    assert res.diagnostics["n_clipped"] == 1
    assert res.diagnostics["triggered"] is True
    assert isinstance(res.diagnostics["warning"], str) and res.diagnostics["warning"]
    assert res.policy == "clip_warn"
    assert_close(res.matrix, res.matrix.T, atol=1e-300, rtol=0.0, label="exactly symmetric")


def test_g_psd_unit_diagonal_repair():
    res = _quiet(psd_repair, A, unit_diagonal=True)
    o = econ.psd_clip(A, unit_diagonal=True)
    assert_close(res.matrix, UNIT, atol=1e-14, rtol=0.0, label="closed form")
    assert_close(res.matrix, o["matrix"], atol=1e-14, rtol=0.0, label="oracle")
    assert_close(np.diag(res.matrix), np.ones(3), rtol=1e-16, label="exactly unit diagonal (set, not rounded)")
    assert_close(res.matrix, res.matrix.T, atol=1e-300, rtol=0.0, label="exactly symmetric")
    assert_close(res.diagnostics["final_eigvals"], [0.0, 1.5, 1.5], atol=1e-14, rtol=0.0)
    assert_close(res.diagnostics["final_eigvals"], o["final_eigvals"], atol=1e-14, rtol=0.0)
    # max_abs_change is the clip step (before the rescale), as in the oracle; the final change is recorded
    assert_close(res.max_abs_change, o["max_abs_change"], atol=1e-14, rtol=0.0)
    assert_close(res.diagnostics["max_abs_change_final"], float(np.max(np.abs(UNIT - A))), atol=1e-14,
                 rtol=0.0)
    assert res.rank == 2 and math.isinf(res.cond)
    assert res.diagnostics["unit_diagonal"] is True


def test_policy_raise_refuses_a_and_names_s():
    assert econ.psd_needs_repair(A)
    with pytest.raises(ValueError, match=r"\bS\b") as ei:
        psd_repair(A, policy="raise")
    assert "-0.8" in str(ei.value) or "min" in str(ei.value)


def test_rounding_negatives_after_the_rescale_neither_raise_nor_warn():
    """Re-running the repair with ``policy="raise"`` on the repaired unit-diagonal matrix: its smallest
    eigenvalue is a rounding value (≈ ±4e-33 ... 1e-16), far above −tol = −1e-12·trace/N, so it does not raise
    or warn (default tol); a negative rounding eigenvalue is still clipped and counted."""
    M = psd_repair(A, unit_diagonal=True).matrix
    assert not econ.psd_needs_repair(M)
    res = _quiet(psd_repair, M, policy="raise")
    assert res.diagnostics["triggered"] is False and res.diagnostics["warning"] is None
    assert_close(res.matrix, UNIT, atol=1e-14, rtol=0.0)
    ev = econ.psd_clip(M)["eigvals"]
    assert res.diagnostics["n_clipped"] == int(np.count_nonzero(ev < 0.0))
    assert_close(res.diagnostics["tol"], 1e-12 * np.trace(M) / 3.0, rtol=1e-15)
    res2 = _quiet(psd_repair, M)                       # clip_warn: no warning text either
    assert res2.diagnostics["warning"] is None


def test_a_psd_matrix_is_returned_unchanged():
    """Nothing below the floor: no rebuild, so the result is (S + S')/2 bit for bit."""
    S = econ.sample_cov(econ.fixture_cov_panel())
    res = _quiet(psd_repair, S, policy="raise")
    o = econ.psd_clip(S)
    assert_close(res.matrix, 0.5 * (S + S.T), atol=1e-300, rtol=0.0, label="bit for bit")
    assert_close([res.sum_clipped, res.max_abs_change], [0.0, 0.0], atol=1e-300, rtol=0.0)
    assert res.diagnostics["n_clipped"] == 0 and res.diagnostics["triggered"] is False
    assert res.rank == 3 == o["rank"]
    assert_close(res.cond, o["cond"], rtol=1e-10)
    assert_close(res.min_eig, o["min_eig"], rtol=1e-10)


def test_positive_floor():
    res = _quiet(psd_repair, A, floor=0.05)
    o = econ.psd_clip(A, floor=0.05)
    assert_close(res.matrix, o["matrix"], atol=1e-14, rtol=0.0)
    assert_close(res.sum_clipped, 0.85, atol=1e-14, rtol=0.0)
    assert_close(res.diagnostics["final_eigvals"], [0.05, 1.9, 1.9], atol=1e-14, rtol=0.0)
    assert res.rank == 3
    assert_close(res.cond, 1.9 / 0.05, rtol=1e-12)
    # a positive-definite matrix whose smallest eigenvalue is below a positive floor
    S = np.diag([1.0, 0.5, 0.01])
    assert econ.psd_needs_repair(S, floor=0.02)
    with pytest.raises(ValueError, match=r"\bS\b"):
        psd_repair(S, floor=0.02, policy="raise")
    r2 = _quiet(psd_repair, S, floor=0.02)
    assert_close(r2.matrix, np.diag([1.0, 0.5, 0.02]), atol=1e-15, rtol=0.0)
    assert_close(r2.diagnostics["floor"], 0.02, rtol=1e-15)


def test_explicit_tol():
    assert not econ.psd_needs_repair(A, tol=1.0)
    res = _quiet(psd_repair, A, policy="raise", tol=1.0)        # -0.8 >= 0 - 1.0: no trigger
    assert res.diagnostics["triggered"] is False
    assert_close(res.matrix, econ.psd_clip(A)["matrix"], atol=1e-14, rtol=0.0)   # still clipped
    assert res.diagnostics["n_clipped"] == 1
    assert_close(res.diagnostics["tol"], 1.0, rtol=1e-15)


def test_input_is_symmetrized_first():
    K = np.array([[0.0, 0.3, -0.1], [-0.3, 0.0, 0.2], [0.1, -0.2, 0.0]])
    res = psd_repair(A + K)
    assert_close(res.matrix, econ.psd_clip(A)["matrix"], atol=1e-14, rtol=0.0)
    assert_close(res.diagnostics["asymmetry"], 0.6, atol=1e-15, rtol=0.0)


def test_random_indefinite_matrix_matches_the_oracle():
    S = _random_indefinite()
    for unit in (False, True):
        res = _quiet(psd_repair, S, unit_diagonal=unit)
        o = econ.psd_clip(S, unit_diagonal=unit)
        assert_close(res.matrix, o["matrix"], atol=1e-14 * 6, rtol=0.0, label=f"unit={unit}")
        assert_close(res.sum_clipped, o["sum_clipped"], atol=1e-14 * 6, rtol=0.0)
        assert_close(res.max_abs_change, o["max_abs_change"], atol=1e-14 * 6, rtol=0.0)
        assert res.rank == o["rank"]
        assert np.min(np.linalg.eigvalsh(res.matrix)) >= -1e-14


def test_near_psd_matrix_is_repaired_with_a_warning_and_the_change_is_bounded():
    """Catalog MK.C03 acceptance: a near-PSD matrix (one eigenvalue −1e-6) is repaired with a warning under
    "clip_warn" and refused under "raise"; the change is bounded by the reported amount: the spectral norm of
    C − S equals the largest eigenvalue increase, so max |ΔS_ij| ≤ ‖ΔS‖₂ ≤ sum_clipped."""
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    lam = np.array([-1e-6, 0.2, 0.7, 1.4, 2.7])
    S = (Q * lam) @ Q.T
    S = 0.5 * (S + S.T)
    res = _quiet(psd_repair, S)
    o = econ.psd_clip(S)
    assert res.diagnostics["triggered"] is True and res.diagnostics["warning"]
    assert res.diagnostics["n_clipped"] == 1
    assert_close(res.sum_clipped, 1e-6, rtol=1e-8)
    assert_close(res.matrix, o["matrix"], atol=1e-15, rtol=0.0)
    spec = float(np.max(np.abs(np.linalg.eigvalsh(res.matrix - S))))
    assert_close(spec, res.sum_clipped, rtol=1e-8, label="||dS||_2 = the clipped amount")
    assert res.max_abs_change <= spec * (1.0 + 1e-12)
    assert np.min(np.linalg.eigvalsh(res.matrix)) >= -1e-15
    with pytest.raises(ValueError, match=r"\bS\b"):
        psd_repair(S, policy="raise")


def test_one_by_one():
    res = psd_repair(np.array([[-2.0]]))
    assert_close(res.matrix, [[0.0]], atol=1e-300, rtol=0.0)
    assert res.rank == 0 and math.isinf(res.cond)
    assert_close(psd_repair([[4.0]], unit_diagonal=True).matrix, [[1.0]], rtol=1e-16)


# --------------------------------------------------------------------------------------------- #
# result object, labels, refusals
# --------------------------------------------------------------------------------------------- #
def test_result_object_contract():
    res = psd_repair(A)
    assert PSDRepair.__dataclass_params__.frozen and not PSDRepair.__dataclass_params__.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.rank = 3
    assert not res.matrix.flags.writeable
    for f in ("min_eig", "sum_clipped", "max_abs_change", "cond"):
        assert type(getattr(res, f)) is float, f
    assert type(res.rank) is int
    assert res.measure == "P"
    assert {"matrix", "min_eig", "sum_clipped", "max_abs_change", "cond"} <= set(res.units)
    with pytest.raises(TypeError):
        res.diagnostics["n_clipped"] = 0
    assert not res.diagnostics["eigvals"].flags.writeable
    assert psd_repair(A, measure="Q").measure == "Q"
    assert psd_repair(A, measure="traded").measure == "P"
    a = np.array(A)
    psd_repair(a)
    assert_close(a, A, atol=1e-300, rtol=0.0, label="the input is not modified")


@pytest.mark.parametrize("S, kw, name", [
    (np.ones(3), {}, "S"),
    (np.ones((2, 3)), {}, "S"),
    (np.ones((2, 2, 2)), {}, "S"),
    (np.empty((0, 0)), {}, "S"),
    (np.array([[1.0, np.nan], [np.nan, 1.0]]), {}, "S"),
    (np.array([[1.0, np.inf], [np.inf, 1.0]]), {}, "S"),
    (np.eye(2, dtype=bool), {}, "S"),
    (None, {}, "S"),
    (np.zeros((2, 2)), {"unit_diagonal": True}, "S"),     # zero diagonal after the clip: no unit rescale
    (A, {"floor": -0.1}, "floor"),
    (A, {"floor": np.nan}, "floor"),
    (A, {"floor": np.inf}, "floor"),
    (A, {"floor": True}, "floor"),
    (A, {"policy": "clip"}, "policy"),
    (A, {"unit_diagonal": 1}, "unit_diagonal"),
    (A, {"tol": -1e-3}, "tol"),
    (A, {"tol": np.nan}, "tol"),
    (A, {"tol": False}, "tol"),
    (A, {"measure": "nonsense"}, "measure"),
])
def test_refusals_name_the_argument(S, kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        psd_repair(S, **kw)
