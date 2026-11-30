"""``dlab.vol.sabr.hagan_vol``: the Hagan (2002) lognormal vol against independent references (gate G5a).

SB-G1 (ν = 0 identity, exact arithmetic), the ρ = 0 log-moneyness symmetry, SB-G2 (the numpy formula and the
cancellation-free z/x(z) against the 60-digit ``Decimal`` reference of ``_p7_oracle.sabr``) and SB-G4 (the
MS-35 breakdown guard). Goldens come from the oracle or closed forms computed inside the tests, never from
the code under test.

Sources: Phase 7 contract §0.3 SB3, SB4, §6.2 SB-G1, SB-G2, SB-G4 and the symmetry row; Hagan et al. (2002)
eq. (2.17a); ERRATA MS-09, MS-35.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr


@pytest.mark.replication
def test_sb_g1_nu_zero_beta_one_gives_alpha_exactly():
    """Exact: at ν = 0 and β = 1 the expansion collapses to σ_B = α at every strike (z = 0, c = 1)."""
    K = np.array([50.0, 80.0, 100.0, 125.0, 200.0])
    vol = sabr.hagan_vol(K, 100.0, 1.0, 0.25, 1.0, -0.4, 0.0)
    assert vol.shape == K.shape
    assert_close(vol, np.full(5, 0.25), atol=1e-15, label="SB-G1")


def test_rho_zero_symmetry_in_log_moneyness():
    """β = 1, ρ = 0: σ_B depends on |ln(F/K)| only, so σ_B(80) = σ_B(125) at F = 100 (both equal the Decimal
    reference)."""
    v80 = sabr.hagan_vol(80.0, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3)
    v125 = sabr.hagan_vol(125.0, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3)
    ref = O.hagan_vol_dec(80.0, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3)
    assert_close(v80, ref, atol=1e-15, label="sigma_B(80)")
    assert_close(v125, ref, atol=1e-15, label="sigma_B(125)")
    assert_close(v80, v125, atol=1e-15, label="symmetry")


@pytest.mark.parametrize("name, params", [("S1", O.S1), ("S2", O.S2)])
@pytest.mark.parametrize("rho", O.SB_G2_RHOS)
def test_sb_g2_formula_matches_60_digit_decimal(name, params, rho):
    """SB-G2: the vectorized formula against the 60-digit Decimal Hagan on the oracle strike grid, |ρ| ≤ 0.999
    (measured ≤ 3.2e-13 relative)."""
    F, T, _r, a, b, _rho, nu = params
    K = F * np.array(O.SB_G2_K_OVER_F)
    vol = sabr.hagan_vol(K, F, T, a, b, rho, nu)
    ref = np.array([O.hagan_vol_dec(k, F, T, a, b, rho, nu) for k in K])
    assert_close(vol, ref, rtol=1e-12, label=f"SB-G2 {name} rho={rho}")


@pytest.mark.parametrize("rho", O.SB_G2_Z_RHOS)
def test_sb_g2_z_over_x_is_cancellation_free(rho):
    """SB-G2 / SB3: z/x(z) for z ∈ ±[1e-12, 3000] (both sides of the |z| = 1e-6 series cutoff, the z < −1
    rationalized branch) against the Decimal direct form."""
    z = np.array(O.SB_G2_Z)
    got = sabr._zx(z, np.float64(rho))
    ref = np.array([float(O.zx_decimal(zi, rho)) for zi in z])
    assert_close(got, ref, rtol=1e-12, label=f"z/x rho={rho}")
    assert_close(sabr._zx(np.array(0.0), np.float64(rho)), 1.0, atol=1e-15, label="z = 0")


def test_z_over_x_through_the_public_formula_at_large_z():
    """The same branches reached through ``hagan_vol``: β = 1, T = 0, α = 1, so σ_B = z/x(z) with
    z = ν ln(F/K); z from −300 to 300 against the Decimal formula."""
    F = 1.0
    L = np.array([-30.0, -3.0, -0.2, -1e-7, 1e-7, 0.2, 3.0, 30.0])
    K = F * np.exp(-L)
    for rho in (-0.999, -0.5, 0.0, 0.7, 0.999):
        vol = sabr.hagan_vol(K, F, 0.0, 1.0, 1.0, rho, 10.0)
        ref = np.array([O.hagan_vol_dec(k, F, 0.0, 1.0, 1.0, rho, 10.0) for k in K])
        assert_close(vol, ref, rtol=1e-12, label=f"rho={rho}")


def test_return_info_labels_and_codes_on_a_healthy_grid():
    K = np.array([80.0, 100.0, 120.0])
    vol, info = sabr.hagan_vol(K, *O.S1[:2], *O.S1[3:], return_info=True)
    assert info["measure"] == "Q-model:sabr" and info["model_id"] == "sabr"
    assert info["formula"] == "hagan2002_lognormal"
    assert info["code"].tolist() == ["ok"] * 3
    assert info["n_breakdown"] == 0 and info["n_nan_input"] == 0
    F, T, _r, a, b, rho, nu = O.S1
    assert_close(info["correction_factor"], O.correction_factor(K, F, T, a, b, rho, nu), rtol=1e-15,
                 label="correction factor")


def test_sb_g4_breakdown_is_nan_with_code_and_leaves_other_cells_alone():
    """SB-G4 (MS-35): F = 100, T = 10, α .2, β 1, ρ −.9, ν 1.5 has correction factor 1 − 1.078125 < 0 at every
    strike (K-independent at β = 1): NaN with ``hagan_expansion_breakdown``, counted, no warning; the T = 1
    cells of the same call are finite and equal the oracle."""
    F, a, b, rho, nu = 100.0, 0.2, 1.0, -0.9, 1.5
    K = np.array([80.0, 100.0, 125.0])
    T = np.array([[10.0], [1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vol, info = sabr.hagan_vol(K, F, T, a, b, rho, nu, return_info=True)
    assert vol.shape == (2, 3)
    assert np.isnan(vol[0]).all()
    assert info["code"][0].tolist() == ["hagan_expansion_breakdown"] * 3
    assert info["code"][1].tolist() == ["ok"] * 3
    assert info["n_breakdown"] == 3
    assert_close(info["correction_factor"][0], np.full(3, O.correction_factor(100.0, F, 10.0, a, b, rho, nu)),
                 rtol=1e-15, label="factor")
    assert O.correction_factor(100.0, F, 10.0, a, b, rho, nu) < 0.0
    assert_close(vol[1], O.hagan_vol(K, F, 1.0, a, b, rho, nu), rtol=1e-14, label="healthy cells")
    oracle_vol, oracle_codes = O.hagan_vol_coded(K, F, 10.0, a, b, rho, nu)
    assert np.isnan(oracle_vol).all() and list(oracle_codes) == info["code"][0].tolist()


def test_breakdown_scalar_reports_a_string_code():
    vol, info = sabr.hagan_vol(100.0, 100.0, 10.0, 0.2, 1.0, -0.9, 1.5, return_info=True)
    assert isinstance(vol, float) and np.isnan(vol)
    assert info["code"] == "hagan_expansion_breakdown"
    assert isinstance(info["correction_factor"], float)


def test_constants():
    assert sabr.Z_SERIES == O.Z_SERIES
    assert sabr.NU_MAX == O.NU_MAX
    assert sabr.SABR_CODES == ("ok", "hagan_expansion_breakdown", "nan_input", "no_positive_root",
                               "sigma_atm_above_branch_max")
    assert sabr.DELTA_CONVENTIONS == ("alpha_fixed", "atm_fixed", "sticky_strike", "bartlett")
    assert sabr.RISK_HOLDS == ("alpha", "atm")
    assert issubclass(sabr.SABRDensityWarning, UserWarning)
