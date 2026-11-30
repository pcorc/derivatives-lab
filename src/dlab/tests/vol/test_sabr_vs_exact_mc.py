"""Hagan's expansion against exact β = 1 SABR by Monte Carlo (contract §6.2 SB-G16; gate G5).

Replication (approximate): the oracle's Romano-Touzi conditional-mixing estimator (antithetic α paths, trapezoid
∫α²dt, closed-form Black mixing over the conditional lognormal; ``_p7_oracle.sabr.romano_touzi_beta1``) gives the
exact smile up to Monte Carlo and time-step error; the library's ``hagan_vol`` must sit within the expansion's
accuracy: |Δσ| ≤ 5e-4 at ν√T = 0.3, ≤ 4e-3 at ν√T = 0.5, ≤ 1e-3 at the money (non-slow, 50k paths). The MC
standard error is checked to be far below each band (Bonferroni over the cells), so the band measures the
expansion error, not noise.

Sources: Phase 7 contract §6.2 SB-G16, Appendix A; spec SPEC_DERIVATIVES_LAB §3.9 ("Hagan's formula is an
asymptotic expansion"); Hagan et al. (2002) §A; Romano and Touzi (1997) conditional mixing.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import bonferroni_z, independent_seeds
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

F0, T, ALPHA = 100.0, 1.0, 0.2
CASES = {"rho0_nu0.3": ((0.0, 0.3), (70.0, 90.0, 100.0, 110.0, 140.0), 5e-4),
         "rho-0.5_nu0.5": ((-0.5, 0.5), (70.0, 100.0, 125.0, 140.0), 4e-3)}


def _compare(rho, nu, K, tol, n_paths, rng, n_cells):
    K = np.asarray(K, float)
    mc = O.romano_touzi_beta1(F0, T, ALPHA, rho, nu, K, n_paths=n_paths, n_steps=512, seed=rng, batch=10_000)
    hagan = sabr.hagan_vol(K, F0, T, ALPHA, 1.0, rho, nu)
    z = bonferroni_z(n_cells, 0.01)
    assert np.all(z * mc["se_iv"] < 0.5 * tol), f"MC too noisy for the band: se_iv {mc['se_iv']}"
    diff = np.abs(hagan - mc["iv"])
    assert np.all(diff <= tol), f"|Hagan - exact| {diff} exceeds {tol} at K {K}"
    return diff


@pytest.mark.replication
def test_sb_g16_atm_hagan_vs_exact_beta_one():
    """Non-slow: ATM only, 50k antithetic paths, 512 steps, both cases; |Δσ| ≤ 1e-3."""
    rngs = independent_seeds(2, base=7)
    for rng, (key, ((rho, nu), _, _)) in zip(rngs, CASES.items()):
        _compare(rho, nu, [F0], 1e-3, 50_000, rng, 2)


@pytest.mark.slow
@pytest.mark.replication
def test_sb_g16_smile_hagan_vs_exact_beta_one():
    """Slow: 200k antithetic paths, 512 steps over the SB-G16 strikes; bands 5e-4 (ν√T .3) and 4e-3 (ν√T .5)."""
    n_cells = sum(len(c[1]) for c in CASES.values())
    rngs = independent_seeds(2, base=7)
    for rng, (key, ((rho, nu), Ks, tol)) in zip(rngs, CASES.items()):
        _compare(rho, nu, Ks, tol, 200_000, rng, n_cells)
