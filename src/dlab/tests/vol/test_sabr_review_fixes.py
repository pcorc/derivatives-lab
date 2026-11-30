"""``dlab.vol.sabr`` regressions from the Phase 7 independent review (R1-SS-04, R1-SS-05).

R1-SS-04 (SB5 branch rule, MS-35 clarification): when c1 = 1 + (2 - 3 rho^2) nu^2 T / 24 < 0 the only positive
stationary point of g(alpha) = c3 alpha^3 + c2 alpha^2 + c1 alpha is a local minimum, not the top of the
increasing branch; sigma_ATM is reachable at the unique positive root, where g is increasing. Expected alpha: the
positive root of the quadratic c2 alpha^2 + c1 alpha - sigma_ATM = 0 (beta = 1, F^0 = 1), solved in the test,
then checked through the independent oracle S3 ATM vol.

R1-SS-05 (gamma step): with nu = 0 and beta = 1 the Hagan vol is exactly alpha (SB-G1), so every delta
convention equals the Black-76 delta and gamma must equal the closed-form Black-76 gamma
DF phi(d1) / (F sigma sqrt(T)), also for very short expiries where h_F = 1e-4 F is not small against the smile
width F sigma sqrt(T).

Sources: Phase 7 contract §0.3 SB4, SB5, SB6, §6.2 SB-G1, SB-G5; ERRATA MS-09, MS-35; review findings R1-SS-04,
R1-SS-05.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr


def _alpha_c1_negative(s_atm, T, rho, nu):
    c1 = 1.0 + (2.0 - 3.0 * rho * rho) * nu * nu * T / 24.0
    c2 = rho * nu * T / 4.0                              # beta = 1, F^(1 - beta) = 1
    assert c1 < 0.0 and c2 > 0.0, "test design: c1 < 0 with an upward quadratic"
    return (-c1 + math.sqrt(c1 * c1 + 4.0 * c2 * s_atm)) / (2.0 * c2), c1, c2


def test_alpha_from_atm_c1_negative_takes_the_increasing_root():
    F, T, beta, rho, nu, s_atm = 1.0, 10.0, 1.0, 0.99, 3.0, 0.3
    ref, c1, c2 = _alpha_c1_negative(s_atm, T, rho, nu)
    assert 2.0 * c2 * ref + c1 > 0.0                     # g'(alpha) > 0: the increasing branch
    alpha, info = sabr.alpha_from_atm(s_atm, F, T, beta, rho, nu, return_info=True)
    assert info["code"] == "ok"
    assert_close(alpha, ref, rtol=1e-12, label="alpha (c1 < 0)")
    assert_close(O.hagan_atm_vol(F, T, alpha, beta, rho, nu), s_atm, rtol=1e-12, label="round trip")
    assert info["alpha_crit"] == math.inf and info["branch_max"] == math.inf


def test_alpha_from_atm_c1_negative_vector_and_quadratic_with_downward_slope():
    """Vector cells agree with the scalar rule; with c1 < 0 and c2 <= 0 (rho nu < 0) g < 0 for every alpha > 0:
    no positive root, code "no_positive_root" and no negative "branch_max"."""
    F, T, beta, nu = 1.0, 10.0, 1.0, 3.0
    al, info = sabr.alpha_from_atm(np.array([0.3, 0.3]), F, T, beta, np.array([0.99, -0.99]), nu,
                                   return_info=True)
    ref, *_ = _alpha_c1_negative(0.3, T, 0.99, nu)
    assert_close(al[0], ref, rtol=1e-12, label="alpha cell 0")
    assert math.isnan(al[1]) and info["code"].tolist() == ["ok", "no_positive_root"]
    assert not (info["branch_max"][1] < 0.0)


@pytest.mark.parametrize("T", [1.0 / 8760.0, 1e-5, 1e-6])
@pytest.mark.parametrize("conv", ["alpha_fixed", "atm_fixed", "bartlett"])
def test_gamma_matches_black_closed_form_at_short_expiry_when_nu_is_zero(T, conv):
    F, r, a = 100.0, 0.0, 0.2
    s = a * math.sqrt(T)
    K = F * np.exp(np.array([-1.0, 0.0, 1.0]) * s)       # within one smile width of the money
    res = sabr.price(F, K, T, r, a, 1.0, -0.5, 0.0, "call", True, delta_convention=conv)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    gamma_ref = math.exp(-r * T) * norm.pdf(d1) / (F * s)
    assert_close(res.greeks.gamma, gamma_ref, rtol=1e-6, label=f"gamma {conv} T={T}")
