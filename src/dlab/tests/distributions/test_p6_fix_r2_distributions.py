"""Phase 6 review round, area R2-distributions: regression tests for the reviewer findings R2-DIST-1…6.

* R2-DIST-1: a Poisson-normal mixture whose narrowest component sd is far below the old 1e-3 panel floor
  (σ_d 1e-6 … 1e-12, or δ = 0 so every component is narrow) must still equal the Merton series (contract
  §4.4 T2 row, 1e-11·max(S, K)); the full-line mass and martingale checks of the pricer's own nodes stay at
  rounding level; the cost no longer grows as σ_d shrinks.
* R2-DIST-2: (a) at the σ = 0 forward kink (and the T = 0 strike cell) Δ, θ, ρ, ε are the law's one-sided
  σ → 0+ limits, which use P(Z < 0) (not the Black-Scholes ½), and the warning names the law convention;
  (b) ρ and ε stay exact for small s (no fixed absolute finite-difference step).
* R2-DIST-3: the unit-variance t density integrates to 1 at rounding level for ν up to 1e6.
* R2-DIST-5: bool numeric inputs are refused (contract §0.2 D-inf) by law_price, law_smile,
  smile_from_prices and compare_laws.

Goldens: ``_p6_oracle.distributions`` (``merton_price``: an independent Black-Scholes Poisson series;
``mixture_moments``: closed-form P(Z < 0); ``bs_greeks``: closed-form BSM Greeks), Python ``decimal`` for
the asymptotic series of lnΓ(x + ½) − lnΓ(x), and numpy Gauss-Legendre integrals of the library densities.
Never values produced by the code under test.

Sources: Phase 6 interface contract §0.2 (D-inf), §4.2, §4.4 (T2 mixture = Merton, protocol ∫pdf = 1,
Greeks); ERRATA GV-11, M6; R2 (owner decision: Dirac Γ NaN plus a diagnostic).
"""
from __future__ import annotations

import math
import time
import warnings
from decimal import Decimal, getcontext

import numpy as np
import pytest

from dlab.distributions.laws import (Laplace, Normal, PoissonNormalMixture, StudentT, TruncatedStudentT,
                                     std_t_logpdf)
from dlab.distributions.pricing import law_price
from dlab.distributions.smile import compare_laws, law_smile, smile_from_prices
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# --------------------------------------------------------------------------------------------------- #
# R2-DIST-1: narrow mixture components
# --------------------------------------------------------------------------------------------------- #
NARROW = [
    # (lam, mu_j, delta, sigma_d, T): the reviewer's case and harder ones
    (1.0, -0.05, 0.1, 1e-6, 0.5),
    (1.0, -0.05, 0.1, 1e-7, 0.5),
    (1.0, -0.05, 0.1, 1e-12, 0.5),
    (0.5, -0.2, 0.1, 1e-8, 0.25),
    (1.0, -0.05, 0.0, 1e-6, 0.5),          # delta = 0: every component is a narrow spike
]
STRIKES = (60.0, 85.0, 97.5, 100.0, 102.5, 110.0, 130.0, 160.0)


@pytest.mark.parametrize("par", NARROW, ids=lambda p: f"lam{p[0]}-muj{p[1]}-d{p[2]}-sd{p[3]:g}")
def test_mixture_with_narrow_components_equals_merton(par):
    lam, mu_j, delta, sd, T = par
    law = PoissonNormalMixture.from_merton(lam, mu_j, delta, sd, T)
    S, r, q = 100.0, 0.03, 0.01
    K = np.array(STRIKES)
    # delta = 0: the law is a comb of spikes; the deep OTM puts K 60 / 85 (3.1e-12 / 1.2e-3) depend on
    # spikes lighter than tail_abs/N at the tail_rel level, so they are NaN with "tail_bound_exceeded" (the
    # honest refusal), never a wrong number
    flagged = (K <= 85.0) if delta == 0.0 else np.zeros(K.size, dtype=bool)
    for right in ("call", "put"):
        res = law_price(S, K, T, r, law.sigma_total, q, right, law=law)
        codes = np.asarray(res.diagnostics["code"])
        assert np.all(codes[~flagged] == "ok") and np.all(codes[flagged] == "tail_bound_exceeded"), codes
        assert np.all(np.isnan(res.price[flagged]))
        ref = np.array([OD.merton_price(S, k, T, r, sd, q, right, lam=lam, mu_j=mu_j, delta=delta)
                        for k in K[~flagged]])
        err = np.abs(res.price[~flagged] - ref)
        assert np.all(err <= 1e-11 * np.maximum(S, K[~flagged])), (right, err)


@pytest.mark.parametrize("par", NARROW, ids=lambda p: f"lam{p[0]}-muj{p[1]}-d{p[2]}-sd{p[3]:g}")
def test_mixture_quadrature_mass_and_martingale_on_the_pricer_nodes(par):
    """∫ f_Z − 1 and ∫ e^{μ+sz} f_Z − 1 over the pricer's full range on its own nodes (contract §4.4 T0):
    before the fix the mass error was −0.40 at σ_d 1e-6 and −0.61 at σ_d 1e-7 (the n = 0 spike missed)."""
    from dlab.distributions import pricing

    law = PoissonNormalMixture.from_merton(*par)
    mass, share = pricing._quad_moments(law, [law.s, 0.5 * law.s])
    assert np.all(np.abs(mass) <= 1e-13) and np.all(np.abs(share) <= 1e-13), (mass, share)


@pytest.mark.performance
def test_narrow_mixture_cost_does_not_grow_as_sigma_d_shrinks():
    """100 strikes at σ_d 1e-3 took ≈ 2 s and 6 strikes at σ_d 1e-6 took 13-14 s before the fix (panels
    shrunk to 4·min sd everywhere); now the narrow components get local panels only. Generous guard 2 s,
    best of two (concurrent load); measured ≈ 0.05-0.1 s alone."""
    K = np.linspace(60.0, 160.0, 100)
    for sd in (1e-3, 1e-6, 1e-10):
        law = PoissonNormalMixture.from_merton(1.0, -0.05, 0.1, sd, 0.5)
        best = math.inf
        for _ in range(2):
            t0 = time.perf_counter()
            law_price(100.0, K, 0.5, 0.03, law.sigma_total, 0.01, law=law)
            best = min(best, time.perf_counter() - t0)
        assert best <= 2.0, f"sigma_d {sd:g}: 100 strikes took {best:.3f} s (guard 2 s)"


# --------------------------------------------------------------------------------------------------- #
# R2-DIST-2 (a): degenerate kink cells use the law's one-sided limits
# --------------------------------------------------------------------------------------------------- #
def _kink_strike(S, T, r, q, b):
    """The float strike nearest S e^{bT} that ``greeks.bsm`` treats as the σ = 0 forward kink (its Γ is NaN)."""
    from dlab.greeks import bsm

    K0 = S * math.exp(b * T)
    for i in range(0, 17):
        for sgn in (1.0, -1.0):
            K = K0
            for _ in range(i):
                K = float(np.nextafter(K, sgn * math.inf))
            if math.isnan(bsm.price(S, K, T, r, 0.0, q, greeks=True).greeks.gamma):
                return K
    raise AssertionError("no float kink strike found")


SKEW = (0.5, -0.2, 0.1, 0.15, 0.25)          # the contract's κ⁻ skewed case (λ .5, μ_J −.2, δ .1, σ_d .15, τ .25)


@pytest.mark.parametrize("rqbT", [(0.0, 0.0, 0.0, 0.25), (0.03, 0.01, 0.02, 0.5)], ids=("r=q=0", "r.03-q.01"))
def test_sigma_zero_forward_kink_greeks_are_the_law_limits(rqbT):
    r, q, b, T = rqbT
    law = PoissonNormalMixture(lam=SKEW[0], mu_j=SKEW[1], delta=SKEW[2], sigma_d=SKEW[3], horizon=SKEW[4])
    pneg = OD.mixture_moments(*SKEW)["pneg"]                  # 0.4345591507630952
    S = 100.0
    K = _kink_strike(S, T, r, q, b)      # the forward kink S e^{-qT} = K e^{-rT} (within rounding)
    eq, DF = math.exp(-q * T), math.exp(-r * T)
    for right, w, I in (("call", 1.0, 1.0 - pneg), ("put", -1.0, pneg)):
        res = law_price(S, K, T, r, 0.0, q, right, law=law, greeks=True)
        g = res.greeks
        assert res.diagnostics["code"] == "degenerate"
        assert_close(g.delta, w * eq * I, rtol=1e-12, label=f"{right} delta")
        assert_close(g.rho, w * K * T * DF * I, rtol=1e-12, label=f"{right} rho")
        assert_close(g.epsilon, -w * S * T * eq * I, rtol=1e-12, label=f"{right} epsilon")
        assert_close(g.theta, w * (q * S * eq - r * K * DF) * I, rtol=1e-12, atol=1e-13, label=f"{right} theta")
        assert_close(g.extras["rho_b"], g.rho + g.epsilon, rtol=1e-12, atol=1e-13)
        assert math.isnan(g.gamma)
        warns = res.diagnostics["warnings"]
        assert not any("half convention" in x for x in warns), warns
        assert any("P(Z<0)" in x and "law" in x for x in warns), warns
        # continuity: the live pricer at a tiny sigma approaches the same one-sided limits
        live = law_price(S, K, T, r, 1e-9, q, right, law=law, greeks=True).greeks
        for f in ("delta", "rho", "epsilon"):
            assert_close(getattr(live, f), getattr(g, f), rtol=1e-6, label=f"{right} {f} at sigma 1e-9")


def test_expired_strike_cell_delta_is_the_law_limit():
    """T = 0 at S = K (σ > 0): z_k → 0 as T → 0+, so Δ_C → 1 − P(Z<0), Δ_P → −P(Z<0)."""
    law = PoissonNormalMixture(lam=SKEW[0], mu_j=SKEW[1], delta=SKEW[2], sigma_d=SKEW[3], horizon=SKEW[4])
    pneg = OD.mixture_moments(*SKEW)["pneg"]
    c = law_price(100.0, 100.0, 0.0, 0.03, 0.2, 0.01, "call", law=law, greeks=True)
    p = law_price(100.0, 100.0, 0.0, 0.03, 0.2, 0.01, "put", law=law, greeks=True)
    assert_close(c.greeks.delta, 1.0 - pneg, rtol=1e-12)
    assert_close(p.greeks.delta, -pneg, rtol=1e-12)
    assert not any("half convention" in x for x in c.diagnostics["warnings"])


@pytest.mark.parametrize("law", [Normal(), Laplace(), TruncatedStudentT(nu=4.0)], ids=lambda x: x.name)
def test_symmetric_law_kink_values_stay_the_half_convention(law):
    """P(Z<0) = ½ for the symmetric laws, so their kink values coincide with Black-Scholes's."""
    from dlab.greeks import bsm

    K = _kink_strike(100.0, 0.5, 0.03, 0.01, 0.02)
    res = law_price(100.0, K, 0.5, 0.03, 0.0, 0.01, law=law, greeks=True)
    ref = bsm.price(100.0, K, 0.5, 0.03, 0.0, 0.01, greeks=True).greeks
    assert math.isnan(ref.gamma) and math.isnan(res.greeks.gamma)
    for f in ("delta", "theta", "rho", "epsilon"):
        assert_close(getattr(res.greeks, f), getattr(ref, f), rtol=1e-14, atol=1e-15, label=f)
    assert_close(res.greeks.vega, ref.vega * law.mean_abs() * math.sqrt(0.5 * math.pi), rtol=1e-14)
    assert any("P(Z<0) = 0.5" in x for x in res.diagnostics["warnings"])


# --------------------------------------------------------------------------------------------------- #
# R2-DIST-2 (b): rho / epsilon (and theta) exact at small s
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("sig", [1e-3, 1e-4, 1e-5, 1e-6])
@pytest.mark.parametrize("right", ["call", "put"])
def test_normal_law_rho_epsilon_theta_match_bsm_at_small_sigma(sig, right):
    """Before the fix the fixed step h = 1e-4 gave ρ, ε relative errors 1.6e-3 at σ 1e-4 and 0.217 at σ 1e-5."""
    S, K, T, r, q = 100.0, 100.5, 0.25, 0.03, 0.01
    g = law_price(S, K, T, r, sig, q, right, law=Normal(), method="quad", greeks=True).greeks
    ref = OD.bs_greeks(S, K, T, r, sig, q, right)
    for f in ("rho", "epsilon", "theta", "delta"):
        assert_close(getattr(g, f), ref[f], rtol=1e-9, atol=1e-12 * S, label=f"{f} at sigma {sig:g}")


@pytest.mark.parametrize("method", ["auto", "quad"])
def test_laplace_rho_epsilon_theta_against_oracle_finite_differences(method):
    """Laplace (closed form and quadrature): ρ, ε, θ against Richardson differences of the oracle's own
    closed-form price (rel 1e-8)."""
    S, K, T, r, q, sig = 100.0, 110.0, 0.5, 0.03, 0.01, 0.2

    def rich(f, x, h):
        d1 = (f(x + h) - f(x - h)) / (2 * h)
        d2 = (f(x + 2 * h) - f(x - 2 * h)) / (4 * h)
        return (4 * d1 - d2) / 3

    for right in ("call", "put"):
        g = law_price(S, K, T, r, sig, q, right, law=Laplace(), greeks=True, method=method).greeks
        rho = rich(lambda x: OD.laplace_price(S, K, T, x, sig, q, right), r, 1e-4)
        eps = rich(lambda x: OD.laplace_price(S, K, T, r, sig, x, right), q, 1e-4)
        theta = -rich(lambda x: OD.laplace_price(S, K, x, r, sig, q, right), T, 1e-4)
        assert_close(g.rho, rho, rtol=1e-8, label=f"{right} rho")
        assert_close(g.epsilon, eps, rtol=1e-8, label=f"{right} epsilon")
        assert_close(g.theta, theta, rtol=1e-8, label=f"{right} theta")


# --------------------------------------------------------------------------------------------------- #
# R2-DIST-3: t normalizing constant at large nu
# --------------------------------------------------------------------------------------------------- #
def _gl_mass(pdf, lo, hi, panels=400, nodes=32):
    xg, wg = np.polynomial.legendre.leggauss(nodes)
    edges = np.linspace(lo, hi, panels + 1)
    h = np.diff(edges)[:, None]
    z = edges[:-1, None] + 0.5 * h * (xg + 1.0)
    return math.fsum((np.asarray(pdf(z.ravel())) * (0.5 * h * wg).ravel()).tolist())


@pytest.mark.parametrize("nu", [1e3, 1e5, 3e5, 1e6, 1e8])
def test_student_t_density_integrates_to_one_at_large_nu(nu):
    """Before the fix ∫pdf − 1 was 3.5e-11 at ν 1e5 and 2.1e-10 at ν 1e6 (``betaln`` error)."""
    for law in (StudentT(nu=nu), TruncatedStudentT(nu=nu)):
        lo, hi = (-40.0, 40.0) if law.name == "student_t" else (-law.truncation_sd, law.truncation_sd)
        mass = _gl_mass(law.pdf, lo, hi)
        assert abs(mass - 1.0) <= 1e-13, (law.name, nu, mass - 1.0)


@pytest.mark.parametrize("nu", [120.0, 600.0, 2e3, 1e5, 3e5, 1e6, 1e9])
def test_std_t_log_constant_against_the_decimal_asymptotic_series(nu):
    """ln f(0) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)), the Γ difference from its asymptotic series
    ½ln x − 1/(8x) + 1/(192x³) − 1/(640x⁵) + 17/(14336x⁷) (x = ν/2; next term ~1.7e-3/x⁹) in 50-digit decimal."""
    getcontext().prec = 50
    x = Decimal(nu) / 2
    pi = Decimal("3.14159265358979323846264338327950288419716939937510")
    gam = x.ln() / 2 - 1 / (8 * x) + 1 / (192 * x ** 3) - 1 / (640 * x ** 5) + Decimal(17) / (14336 * x ** 7)
    ref = float(gam - (pi * (Decimal(nu) - 2)).ln() / 2)
    # atol: a few ulps of the terms ½ln x ≈ ½ln(π(ν−2)) ≈ 3-11 that cancel (before the fix: 3e-11 at ν 1e5,
    # 2.1e-10 at ν 1e6)
    assert_close(float(std_t_logpdf(0.0, nu)), ref, rtol=0.0, atol=4e-15, label=f"ln f(0) at nu {nu:g}")


# --------------------------------------------------------------------------------------------------- #
# R2-DIST-5: bools refused where a number is required
# --------------------------------------------------------------------------------------------------- #
ARGS = dict(S=100.0, K=110.0, T=0.5, r=0.03, sigma=0.2, q=0.01)


@pytest.mark.parametrize("name", list(ARGS))
@pytest.mark.parametrize("bad", [True, np.bool_(False), np.array([True, False]), [1.0, True]],
                         ids=("bool", "np.bool_", "bool-array", "list-with-bool"))
def test_law_price_refuses_bool_inputs(name, bad):
    kw = dict(ARGS)
    kw[name] = bad
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        law_price(kw["S"], kw["K"], kw["T"], kw["r"], kw["sigma"], kw["q"], law=TruncatedStudentT(nu=4.0))


@pytest.mark.parametrize("name", list(ARGS))
def test_smiles_refuse_bool_inputs(name):
    kw = dict(ARGS)
    kw[name] = True
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        law_smile(Laplace(), kw["S"], kw["K"], kw["T"], kw["r"], kw["sigma"], kw["q"])
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        compare_laws([Laplace()], kw["S"], [kw["K"]], kw["T"], kw["r"], kw["sigma"], kw["q"])
    if name != "sigma":
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            smile_from_prices(1.0, kw["S"], kw["K"], kw["T"], kw["r"], kw["q"], otm_right="call",
                              measure="Q-model:law:laplace")
    with pytest.raises(ValueError, match=r"\botm_price\b"):
        smile_from_prices(True, 100.0, 110.0, 0.5, 0.03, 0.01, otm_right="call", measure="Q-model:law:laplace")
