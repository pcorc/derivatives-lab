"""Model-free invariants of the law pricer (tier T0; contract §4.4 "T0 invariants" row).

For every pricing law (Normal, Laplace by closed form and quadrature, truncated t ν 3 / 4, the mixture):

* put-call parity C − P = DF(F − K) with BOTH sides priced directly by their own payoff integrals (the
  in-the-money side too, ``pricing._direct_price``), ≤ 1e-12·max(S, K);
* the martingale and the normalization on the pricer's own nodes: E e^X − 1 and ∫f_X − 1 ≤ 1e-13
  (``pricing._quad_moments``);
* calls non-increasing and convex in K on non-uniform strike grids (second differences ≥ −1e-12·S), and the
  no-arbitrage bounds DF(F − K)⁺ ≤ C ≤ DF·F;
* Breeden-Litzenberger: ``dlab.measures.q_density_from_calls`` on a uniform strike grid (h = 1e-3·K) returns the
  law's terminal density f_X(ln(K/F))/K (f_X from the oracle law, rel 1e-4; measured 1.1e-5 by the readers),
  and the homogeneity S²Γ = K²C_KK at h = 1e-3·K (rel 1e-4);
* scale homogeneity C(λS, λK) = λ·C(S, K).

Sources: Phase 6 interface contract §4.4 (T0 row); IMPLEMENTATION_PLAN §5 (tier T0); SPEC_GREEKS §9.4;
ERRATA M6 (Γ = DF·K·f_X(k)/S², verified).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT
from dlab.distributions.pricing import _direct_price, _quad_moments, law_price
from dlab.measures import q_density_from_calls
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

M0 = OD.M0
S0, T0, R0, Q0, SIG0 = M0["S"], M0["T"], M0["r"], M0["q"], M0["sigma"]
MERTON = (1.0, -0.05, 0.1, 0.2, 0.5)
CASES = [(Normal(), "auto"), (Laplace(), "auto"), (Laplace(), "quad"), (TruncatedStudentT(nu=3.0), "auto"),
         (TruncatedStudentT(nu=4.0), "auto"), (PoissonNormalMixture.from_merton(*MERTON), "auto")]


def _id(case):
    law, method = case
    return f"{law.name}{''.join(f'{v:g}' for v in law.params.values())}-{method}"


def _oracle(law):
    if law.name == "normal":
        return OD.NormalZ()
    if law.name == "laplace":
        return OD.LaplaceZ()
    if law.name == "t_trunc":
        return OD.TruncTZ(law.nu, law.truncation_sd)
    return OD.MixtureZ(*MERTON)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.mark.invariant
@pytest.mark.parametrize("case", [c for c in CASES if not (c[0].name == "laplace" and c[1] == "auto")], ids=_id)
def test_put_call_parity_with_both_sides_priced_directly(case):
    """(The Laplace closed form has no payoff integral: its quadrature case covers the law.)"""
    law, method = case
    K = np.array([40.0, 70.0, 95.0, 100.0, 101.0, 110.0, 140.0, 200.0])
    for T, sig in ((0.5, 0.2), (2.0, 0.4)):
        c = _direct_price(law, S0, K, T, R0, sig, Q0, "call")
        p = _direct_price(law, S0, K, T, R0, sig, Q0, "put")
        fwd = S0 * math.exp(-Q0 * T) - K * math.exp(-R0 * T)
        scale = np.maximum(S0, K)
        assert_close((c - p) / scale, fwd / scale, atol=1e-12, label=f"T {T}")
        lib_c = law_price(S0, K, T, R0, sig, Q0, "call", law=law).price
        assert_close(lib_c / scale, c / scale, atol=1e-12, label="library (OTM + parity) vs direct")


@pytest.mark.invariant
@pytest.mark.parametrize("case", [c for c in CASES if c[1] == "auto" or c[0].name == "laplace"], ids=_id)
def test_martingale_and_normalization_on_the_pricer_nodes(case):
    law, _ = case
    for s in (0.05, 0.1414, 0.5657, 1.0):
        mass, share = _quad_moments(law, s)
        assert_close(mass, 0.0, atol=1e-13, label=f"int f - 1 at s {s}")
        assert_close(share, 0.0, atol=1e-13, label=f"E e^X - 1 at s {s}")


@pytest.mark.invariant
@pytest.mark.parametrize("case", CASES, ids=_id)
def test_calls_are_monotone_convex_and_inside_the_bounds(case):
    law, method = case
    rng = np.random.default_rng(42)
    K = np.sort(np.concatenate([rng.uniform(20.0, 400.0, 150), [100.0, 101.005, 60.0]]))
    for T, sig in ((0.5, 0.2), (0.05, 0.3), (2.0, 0.4)):
        C = np.asarray(law_price(S0, K, T, R0, sig, Q0, "call", law=law, method=method).price)
        DF = math.exp(-R0 * T)
        fwd = S0 * math.exp(-Q0 * T)
        dK = np.diff(K)
        dC = np.diff(C)
        assert np.all(dC <= 1e-12 * S0), "non-increasing"
        slope = dC / dK
        assert np.all(slope >= -DF - 1e-12), "slope bound dC/dK >= -DF"
        second = np.diff(slope) * np.minimum(dK[1:], dK[:-1])
        assert np.all(second >= -1e-12 * S0), (second.min(), "convex")
        assert np.all(C >= np.maximum(fwd - K * DF, 0.0) - 1e-12 * S0)
        assert np.all(C <= fwd + 1e-12 * S0)


@pytest.mark.invariant
@pytest.mark.parametrize("case", [c for c in CASES if c[1] == "auto"], ids=_id)
def test_breeden_litzenberger_and_gamma_homogeneity(case):
    """q_density_from_calls on C(K) at spacing 1e-3·K returns f_X(ln(K/F))/K; S²Γ = K²C_KK (rel 1e-4). The
    probe strikes avoid the Laplace density kink at k = μ (K = F e^μ ≈ 100.0 at M0), where a second difference
    of width 2h is not a derivative."""
    law, _ = case
    orc = _oracle(law)
    s = SIG0 * math.sqrt(T0)
    mu = -orc.log_mgf(s)
    F = S0 * math.exp((R0 - Q0) * T0)
    for Kc in (85.0, 93.0, 115.0):
        h = 1e-3 * Kc
        K = Kc + h * np.arange(-2, 3)
        C = np.asarray(law_price(S0, K, T0, R0, SIG0, Q0, "call", law=law).price)
        bl = q_density_from_calls(K, C, T0, R0, S=S0, q=Q0)
        x = np.log(bl["strikes"] / F)
        f_st = np.array([math.exp(orc.logpdf((xi - mu) / s)) / s for xi in x]) / bl["strikes"]
        assert_close(bl["density"], f_st, rtol=1e-4, label=f"BL density at K {Kc}")
        g = law_price(S0, Kc, T0, R0, SIG0, Q0, "call", law=law, greeks=True).greeks.gamma
        ckk = (C[3] - 2.0 * C[2] + C[1]) / (h * h)
        assert_close(S0 * S0 * g, Kc * Kc * ckk, rtol=1e-4, label=f"S^2 Gamma = K^2 C_KK at K {Kc}")


@pytest.mark.invariant
@pytest.mark.parametrize("case", CASES, ids=_id)
def test_scale_homogeneity(case):
    law, method = case
    K = np.array([70.0, 100.0, 130.0])
    base = np.asarray(law_price(S0, K, T0, R0, SIG0, Q0, "put", law=law, method=method).price)
    for lam in (0.01, 37.0):
        scaled = np.asarray(law_price(lam * S0, lam * K, T0, R0, SIG0, Q0, "put", law=law, method=method).price)
        assert_close(scaled, lam * base, rtol=1e-13, label=f"lambda {lam}")
