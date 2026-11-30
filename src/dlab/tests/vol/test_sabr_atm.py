"""``dlab.vol.sabr.hagan_atm_vol`` and the near-ATM behaviour of ``hagan_vol`` (SB-G3; gate G5a).

The S3 ATM limit at the MS-09 set S2, strikes approaching F from both sides (including across the
|z| = 1e-6 series cutoff) against the 60-digit ``Decimal`` reference, and the naive z/x(z) as a negative
control (off by ~1e-6 in vol at K = f(1 ± 1e-12), MS-09 clarification).

Sources: Phase 7 contract §0.3 SB3, SB4, §6.2 SB-G3; Hagan et al. (2002) eq. (2.18) / S3; ERRATA MS-09, MS-35.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

F2, T2, _R2, A2, B2, RHO2, NU2 = O.S2


@pytest.mark.replication
def test_sb_g3_atm_vol_of_the_ms09_set():
    """Exact replication (MS-09): σ_ATM of S2 by the S3 closed form, equal to σ_B(F, F) and to the Decimal
    formula at K = F."""
    got = sabr.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2)
    assert isinstance(got, float)
    assert_close(got, O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2), atol=1e-15, label="oracle S3")
    assert_close(got, O.hagan_vol_dec(F2, F2, T2, A2, B2, RHO2, NU2), atol=1e-15, label="Decimal at K = F")
    assert_close(sabr.hagan_vol(F2, F2, T2, A2, B2, RHO2, NU2), got, rtol=1e-15, label="hagan_vol(F, F)")


@pytest.mark.replication
def test_sb_g3_near_atm_strikes_against_decimal():
    """K = f(1 ∓ 1e-4), f(1 ∓ 1e-6) (atol 1e-13) and K = f(1 ± 1e-12) (atol 1e-15) against Decimal."""
    K_near = F2 * np.array([1 - 1e-4, 1 - 1e-6, 1 + 1e-6, 1 + 1e-4])
    got = sabr.hagan_vol(K_near, F2, T2, A2, B2, RHO2, NU2)
    ref = np.array([O.hagan_vol_dec(k, F2, T2, A2, B2, RHO2, NU2) for k in K_near])
    assert_close(got, ref, atol=1e-13, label="near ATM")
    K_tiny = F2 * np.array([1 - 1e-12, 1 + 1e-12])
    got = sabr.hagan_vol(K_tiny, F2, T2, A2, B2, RHO2, NU2)
    ref = np.array([O.hagan_vol_dec(k, F2, T2, A2, B2, RHO2, NU2) for k in K_tiny])
    assert_close(got, ref, atol=1e-15, label="K = f(1 +/- 1e-12)")
    naive = np.asarray(O.hagan_vol_naive(K_tiny, F2, T2, A2, B2, RHO2, NU2), dtype=float)
    assert np.all(np.abs(naive - ref) > 1e-7), "negative control: the naive z/x(z) must miss here"


@pytest.mark.parametrize("rho", [-0.999, -0.3, 0.0, 0.5, 0.999])
def test_continuity_across_the_series_cutoff(rho):
    """Strikes whose |z| straddles Z_SERIES = 1e-6 (z = ν/α·m·ln(F/K)): the series and log1p branches both
    match Decimal to 1e-12 relative."""
    F, T, a, b, nu = 100.0, 1.0, 0.2, 1.0, 0.5
    z = np.array([-1.5e-6, -1.0001e-6, -0.9999e-6, -1e-9, 1e-9, 0.9999e-6, 1.0001e-6, 1.5e-6])
    K = F * np.exp(-z * a / nu)
    got = sabr.hagan_vol(K, F, T, a, b, rho, nu)
    ref = np.array([O.hagan_vol_dec(k, F, T, a, b, rho, nu) for k in K])
    assert_close(got, ref, rtol=1e-12, label=f"cutoff rho={rho}")


def test_atm_vol_vectorizes_and_equals_hagan_vol_at_the_money():
    F = np.array([0.03, 0.05, 0.07])
    T = np.array([[0.5], [2.0]])
    got = sabr.hagan_atm_vol(F, T, A2, B2, RHO2, NU2)
    assert got.shape == (2, 3)
    assert_close(got, O.hagan_atm_vol(F, T, A2, B2, RHO2, NU2), rtol=1e-14, label="oracle")
    assert_close(got, sabr.hagan_vol(F, F, T, A2, B2, RHO2, NU2), rtol=1e-15, label="hagan_vol(F, F)")


def test_atm_vol_breakdown_is_nan():
    """SB4 / MS-35: correction factor −0.078125 (the raw S3 value is −0.015625) gives NaN, never a negative
    vol; a healthy cell of the same call is finite."""
    raw = O.hagan_atm_vol(100.0, 10.0, 0.2, 1.0, -0.9, 1.5)
    assert raw < 0.0
    got = sabr.hagan_atm_vol(100.0, np.array([10.0, 1.0]), 0.2, 1.0, -0.9, 1.5)
    assert np.isnan(got[0])
    assert_close(got[1], O.hagan_atm_vol(100.0, 1.0, 0.2, 1.0, -0.9, 1.5), rtol=1e-15, label="T = 1")
    assert np.isnan(sabr.hagan_atm_vol(100.0, 10.0, 0.2, 1.0, -0.9, 1.5))
