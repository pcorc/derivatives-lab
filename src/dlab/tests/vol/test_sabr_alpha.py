"""``dlab.vol.sabr.alpha_from_atm``: α from σ_ATM by the ATM cubic with the MS-35 branch rule (SB-G5; G5a).

References: ``_p7_oracle.sabr.atm_cubic_coeffs`` / ``alpha_from_atm`` (the SB5 rule in its own code) and
exact round trips through the oracle's S3 ATM vol.

Sources: Phase 7 contract §0.3 SB5, §6.2 SB-G5; spec SPEC_DERIVATIVES_LAB §3.9, §6.8; ERRATA MS-09, MS-35.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

F2, T2, _R2, A2, B2, RHO2, NU2 = O.S2
#: contract SB-G5 branch cases: (f, T, beta, rho, nu), sigma_ATM values
BRANCH = {"beta0.5": ((0.05, 10.0, 0.5, -0.9, 1.0), (0.10, 0.155, 0.16)),
          "beta1": ((100.0, 10.0, 1.0, -0.9, 1.5), (0.02, 0.0263, 0.2))}


def _sorted(roots):
    r = np.asarray(roots, dtype=complex)
    return r[np.lexsort((r.imag, r.real))]


@pytest.mark.replication
def test_sb_g5_ms09_cubic_roots_and_alpha():
    """Exact replication (MS-09): the S2 cubic has the real root α = .03 and a complex pair; the smallest
    positive real root is returned."""
    s_atm = O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2)
    alpha, info = sabr.alpha_from_atm(s_atm, F2, T2, B2, RHO2, NU2, return_info=True)
    ref = O.alpha_from_atm(s_atm, F2, T2, B2, RHO2, NU2)
    assert isinstance(alpha, float) and info["code"] == "ok"
    assert_close(alpha, ref["alpha"], atol=1e-14, label="alpha")
    assert_close(alpha, A2, atol=1e-14, label="alpha = .03")
    got, ref_roots = _sorted(info["roots"]), _sorted(np.roots(O.atm_cubic_coeffs(s_atm, F2, T2, B2, RHO2, NU2)))
    assert_close(got.real, ref_roots.real, atol=1e-12, label="roots (real parts)")
    assert_close(got.imag, ref_roots.imag, atol=1e-12, label="roots (imaginary parts)")
    assert np.count_nonzero(np.abs(np.asarray(info["roots"]).imag) > 1.0) == 2
    assert info["branch_max"] == np.inf and info["alpha_crit"] == np.inf


@pytest.mark.parametrize("case", ["beta0.5", "beta1"])
def test_sb_g5_branch_rule(case):
    """MS-35: σ_ATM below the branch maximum maps to the root on the increasing branch; above it NaN with
    ``sigma_atm_above_branch_max`` and the maximum reachable σ_ATM reported."""
    (f, T, b, rho, nu), sigmas = BRANCH[case]
    s = np.array(sigmas)
    alpha, info = sabr.alpha_from_atm(s, f, T, b, rho, nu, return_info=True)
    refs = [O.alpha_from_atm(x, f, T, b, rho, nu) for x in sigmas]
    assert info["code"].tolist() == [r["code"] for r in refs] == ["ok", "ok", "sigma_atm_above_branch_max"]
    assert_close(alpha[:2], np.array([r["alpha"] for r in refs[:2]]), rtol=1e-8, label="alpha")
    assert np.isnan(alpha[2])
    assert_close(info["branch_max"], np.full(3, refs[0]["branch_max"]), rtol=1e-8, label="branch max")
    assert_close(info["alpha_crit"], np.full(3, refs[0]["alpha_crit"]), rtol=1e-8, label="alpha_crit")
    # the returned roots lie on the increasing branch and reproduce sigma_atm
    assert np.all(alpha[:2] < info["alpha_crit"][:2])
    assert_close(O.hagan_atm_vol(f, T, alpha[:2], b, rho, nu), s[:2], rtol=1e-12, label="round trip")


@pytest.mark.parametrize("beta, rho, nu, T", list(itertools.product((0.0, 0.3, 0.5, 0.9, 1.0), (-0.7, 0.0, 0.4),
                                                                      (0.0, 0.3, 1.0), (0.0, 0.25, 2.0))))
def test_round_trip_alpha_to_atm_to_alpha(beta, rho, nu, T):
    """α → σ_ATM (oracle S3) → α on the increasing branch, including the degree drops (β = 1: quadratic;
    β = 1, ρν = 0: linear; T = 0: linear)."""
    F = 0.05 if beta < 1.0 else 100.0
    alphas = np.array([0.2, 0.5, 1.0]) * (0.2 * F ** (1.0 - beta))
    s = np.asarray(O.hagan_atm_vol(F, T, alphas, beta, rho, nu), dtype=float)
    ref = [O.alpha_from_atm(x, F, T, beta, rho, nu) for x in s]
    on_branch = np.array([r["code"] == "ok" and np.isclose(r["alpha"], a, rtol=1e-9) for r, a in zip(ref, alphas)])
    got = sabr.alpha_from_atm(s, F, T, beta, rho, nu)
    assert_close(got[on_branch], alphas[on_branch], rtol=1e-12, label="round trip")
    assert_close(got, np.array([r["alpha"] for r in ref]), rtol=1e-12, label="oracle rule")


def test_degree_drops_are_exact():
    """β = 1, ν = 0: σ_ATM = α; β = 1, ρ = 0: α = σ_ATM / c1; T = 0: α = σ_ATM·F^{1−β}."""
    assert_close(sabr.alpha_from_atm(0.2, 100.0, 1.0, 1.0, -0.5, 0.0), 0.2, rtol=1e-15, label="nu = 0")
    c1 = 1.0 + 2.0 * 0.5**2 * 1.0 / 24.0
    assert_close(sabr.alpha_from_atm(0.2, 100.0, 1.0, 1.0, 0.0, 0.5), 0.2 / c1, rtol=1e-15, label="rho = 0")
    assert_close(sabr.alpha_from_atm(0.2, 0.05, 0.0, 0.5, -0.3, 0.4), 0.2 * 0.05**0.5, rtol=1e-15, label="T = 0")


def test_no_positive_root():
    """β = 1, ρ −.9, ν 3, T 10: c1 < 0 and c2 < 0, so g(α) < 0 for every α > 0 and there is no stationary
    point on α > 0: NaN with ``no_positive_root`` (as the oracle)."""
    args = (0.2, 100.0, 10.0, 1.0, -0.9, 3.0)
    ref = O.alpha_from_atm(*args)
    assert ref["code"] == "no_positive_root"
    alpha, info = sabr.alpha_from_atm(*args, return_info=True)
    assert np.isnan(alpha) and info["code"] == "no_positive_root"
    assert info["branch_max"] == np.inf


def test_vectorized_equals_scalar_cells_and_nan_cells_are_coded():
    s = np.array([0.10, 0.155, np.nan, 0.16])
    f, T, b, rho, nu = 0.05, 10.0, 0.5, -0.9, 1.0
    alpha, info = sabr.alpha_from_atm(s, f, T, b, rho, nu, return_info=True)
    assert alpha.shape == (4,) and info["roots"].shape == (4,) and info["roots"].dtype == object
    assert info["code"].tolist() == ["ok", "ok", "nan_input", "sigma_atm_above_branch_max"]
    for i in (0, 1, 3):
        a_i, inf_i = sabr.alpha_from_atm(float(s[i]), f, T, b, rho, nu, return_info=True)
        assert inf_i["code"] == info["code"][i]
        if i == 3:
            assert np.isnan(a_i) and np.isnan(alpha[i])
        else:
            assert_close(np.array([a_i]), alpha[i:i + 1], rtol=1e-15, label=f"cell {i}")
    assert np.isnan(alpha[2]) and np.isnan(info["branch_max"][2])
