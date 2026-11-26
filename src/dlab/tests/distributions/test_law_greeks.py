"""Law-pricer Greeks (contract DL4, DL6, §4.2, §4.4 "Greeks" row; claim M6, verified correct).

* Laplace at (100, 110, .5, .03, .01, .2): Δ 0.231985214099616, Γ 0.020878669268965, scale-vega 21.605897279839
  (closed form and quadrature) against the oracle's closed forms computed in the test (analytic rel 1e-12) and
  against central finite differences of the price (FD rel 1e-7; Δ and Γ converge at order 2 in h, errors
  2.8e-4 / 2.8e-6 / 2.8e-8 at h 1e-2 / 1e-3 / 1e-4·S).
* Normal law: Δ, Γ, vega = ``greeks.bsm`` (rel 1e-12) and the shape-fixed finite-difference θ, ρ, ε = bsm
  (rel 1e-7); ``extras["rho_b"]`` = ρ + ε = −T·V.
* Truncated t and the mixture: Δ, Γ, vega against the oracle's independent adaptive-quadrature Greeks
  (``law_greeks_quad``, rel 1e-10); θ, ρ, ε against Richardson finite differences of the oracle's price.
* Put-call relations: equal Γ and vega, Δ_C − Δ_P = e^{−qT}, ρ_C − ρ_P = K T e^{−rT}, ε_C − ε_P = −S T e^{−qT},
  θ_C − θ_P = q S e^{−qT} − r K e^{−rT}.
* Higher orders through ``greeks.numerical.numerical_greeks(law_price, ..., model_kwargs={"law": law})`` (a
  callable model): its first-order Greeks agree with the analytic ones and the result carries the law label.

Sources: Phase 6 interface contract §0.3 DL4, DL6, §4.2, §4.4; SPEC_GREEKS §3.8 (Greeks); ERRATA M6;
docs/conventions.md §2 (θ = ∂V/∂t per calendar year, vega per 1.00 σ).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT
from dlab.distributions.pricing import law_price
from dlab.greeks import bsm
from dlab.greeks.numerical import numerical_greeks
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.tests._p6_oracle import distributions as OD

M0 = OD.M0
S0, T0, R0, Q0, SIG0 = M0["S"], M0["T"], M0["r"], M0["q"], M0["sigma"]
LAP = OD.GOLDENS["Laplace"].values
MERTON = (1.0, -0.05, 0.1, 0.2, 0.5)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _rich(f, x, h):
    """Richardson-extrapolated central difference (4 D(h) − D(2h))/3."""
    d1 = (f(x + h) - f(x - h)) / ((x + h) - (x - h))
    d2 = (f(x + 2 * h) - f(x - 2 * h)) / ((x + 2 * h) - (x - 2 * h))
    return (4.0 * d1 - d2) / 3.0


@pytest.mark.parametrize("method", ("auto", "quad"))
def test_laplace_greeks_against_the_closed_forms(method):
    ref = OD.laplace_greeks(S0, 110.0, T0, R0, SIG0, Q0)
    call = law_price(S0, 110.0, T0, R0, SIG0, Q0, "call", law=Laplace(), greeks=True, method=method).greeks
    put = law_price(S0, 110.0, T0, R0, SIG0, Q0, "put", law=Laplace(), greeks=True, method=method).greeks
    tol = 1e-12 if method == "auto" else 1e-11
    assert_close(call.delta, ref["delta_call"], rtol=tol, label="delta call")
    assert_close(put.delta, ref["delta_put"], rtol=tol, label="delta put")
    assert_close(call.gamma, ref["gamma"], rtol=tol, label="gamma")
    assert_close(call.vega, ref["vega"], rtol=tol, label="scale-vega")
    gold = LAP["greeks_K110"]
    assert_close(call.delta, gold["delta_call"], rtol=1e-12)
    assert_close(call.gamma, gold["gamma"], rtol=1e-12)
    assert_close(call.vega, gold["vega"], rtol=tol)
    assert_close(put.vega, call.vega, rtol=1e-12, label="vega(put) = vega(call)")
    assert_close(put.gamma, call.gamma, rtol=1e-12)


def test_laplace_greeks_against_finite_differences():
    """Δ, Γ, vega against central differences of the closed-form price (rel 1e-7); Δ and Γ errors converge at
    order 2 in h (h = 1e-2, 1e-3, 1e-4 · S)."""
    def px(S=S0, sig=SIG0):
        return law_price(S, 110.0, T0, R0, sig, Q0, law=Laplace()).price

    g = law_price(S0, 110.0, T0, R0, SIG0, Q0, law=Laplace(), greeks=True).greeks
    assert_close(_rich(lambda s: px(sig=s), SIG0, 1e-4), g.vega, rtol=1e-7, label="vega vs FD")
    hs = np.array([1e-2, 1e-3, 1e-4]) * S0
    d_err, g_err = [], []
    for h in hs:
        d_err.append(abs((px(S0 + h) - px(S0 - h)) / (2.0 * h) - g.delta))
        g_err.append(abs((px(S0 + h) - 2.0 * px(S0) + px(S0 - h)) / (h * h) - g.gamma))
    assert 1.8 < loglog_slope(hs, d_err) < 2.2, d_err
    assert 1.8 < loglog_slope(hs[:2], g_err[:2]) < 2.2, g_err
    assert_close(d_err, list(LAP["fd_error_delta"].values()), rtol=0.05, label="FD error ladder (documented)")
    assert d_err[-1] < 3e-8                              # the §4.4 ladder: 2.8e-8 at h = 1e-4·S


@pytest.mark.parametrize("right", ("call", "put"))
def test_normal_law_greeks_equal_black_scholes(right):
    K = np.array([60.0, 90.0, 100.0, 110.0, 150.0])
    got = law_price(S0, K, T0, R0, SIG0, Q0, right, law=Normal(), greeks=True).greeks
    ref = bsm.price(S0, K, T0, R0, SIG0, Q0, right, greeks=True).greeks
    for f in ("delta", "gamma", "vega"):
        assert_close(getattr(got, f), getattr(ref, f), rtol=1e-12, atol=1e-14, label=f"{f} analytic")
    for f in ("theta", "rho", "epsilon"):
        assert_close(getattr(got, f), getattr(ref, f), rtol=1e-7, atol=1e-11, label=f"{f} finite difference")
    assert_close(got.extras["rho_b"], got.rho + got.epsilon, rtol=1e-15, atol=1e-15)
    assert_close(got.extras["rho_b"], ref.extras["rho_b"], rtol=1e-7, atol=1e-11, label="rho_b = -T V")
    assert got.vega_kind == "sigma"


@pytest.mark.parametrize("law", [TruncatedStudentT(nu=3.0), TruncatedStudentT(nu=4.0),
                                 PoissonNormalMixture.from_merton(*MERTON)], ids=lambda x: x.name + str(x.params))
def test_quadrature_greeks_against_the_oracle(law):
    if law.name == "t_trunc":
        orc = OD.TruncTZ(law.nu)
    else:
        orc = OD.MixtureZ(*MERTON)
    sig = law.sigma_total if law.name == "poisson_normal_mixture" else SIG0
    for K in (85.0, 100.0, 120.0):
        ref = OD.law_greeks_quad(orc, S0, K, T0, R0, sig, Q0)
        c = law_price(S0, K, T0, R0, sig, Q0, "call", law=law, greeks=True).greeks
        p = law_price(S0, K, T0, R0, sig, Q0, "put", law=law, greeks=True).greeks
        assert_close(c.delta, ref["delta_call"], rtol=1e-10, label=f"delta call K {K}")
        assert_close(p.delta, ref["delta_put"], rtol=1e-10, label=f"delta put K {K}")
        assert_close(c.gamma, ref["gamma"], rtol=1e-10, label=f"gamma K {K}")
        assert_close(c.vega, ref["vega"], rtol=1e-10, label=f"vega K {K}")
        assert_close(p.vega, c.vega, rtol=1e-11, label="vega put = call")

        def opx(T=T0, r=R0, q=Q0):
            return OD.law_price_quad(orc, S0, K, T, r, sig, q, "call")

        assert_close(c.theta, -_rich(lambda T: opx(T=T), T0, 1e-3), rtol=1e-7, label=f"theta K {K}")
        assert_close(c.rho, _rich(lambda r: opx(r=r), R0, 1e-3), rtol=1e-7, label=f"rho K {K}")
        assert_close(c.epsilon, _rich(lambda q: opx(q=q), Q0, 1e-3), rtol=1e-7, label=f"epsilon K {K}")


@pytest.mark.parametrize("law", [Laplace(), TruncatedStudentT(nu=4.0)], ids=lambda x: x.name)
def test_put_call_greek_relations(law):
    K = np.array([80.0, 100.0, 125.0])
    c = law_price(S0, K, T0, R0, SIG0, Q0, "call", law=law, greeks=True).greeks
    p = law_price(S0, K, T0, R0, SIG0, Q0, "put", law=law, greeks=True).greeks
    eq, er = math.exp(-Q0 * T0), math.exp(-R0 * T0)
    assert_close(c.delta - p.delta, eq, rtol=1e-12)
    assert_close(c.gamma, p.gamma, rtol=1e-12)
    assert_close(c.vega, p.vega, rtol=1e-11, atol=1e-12)
    assert_close(c.rho - p.rho, K * T0 * er, rtol=1e-8)
    assert_close(c.epsilon - p.epsilon, -S0 * T0 * eq, rtol=1e-8)
    assert_close(c.theta - p.theta, Q0 * S0 * eq - R0 * K * er, rtol=1e-7, atol=1e-9)


def test_numerical_greeks_drive_the_law_pricer():
    """Higher orders through ``numerical_greeks(law_price, ..., model_kwargs={"law": law})``: first-order Greeks
    agree with the analytic ones (rel 1e-6), vanna / volga / charm are finite, and the law label is recorded."""
    law = TruncatedStudentT(nu=4.0)
    K = np.array([90.0, 110.0])
    num = numerical_greeks(law_price, S0, K, T0, R0, SIG0, Q0, "call", names="all", model_kwargs={"law": law})
    ana = law_price(S0, K, T0, R0, SIG0, Q0, "call", law=law, greeks=True).greeks
    assert_close(num.delta, ana.delta, rtol=1e-6, label="delta")
    assert_close(num.gamma, ana.gamma, rtol=1e-5, label="gamma")
    assert_close(num.vega, ana.vega, rtol=1e-6, label="vega")
    assert_close(num.theta, ana.theta, rtol=1e-5, label="theta")
    for f in ("vanna", "volga", "charm", "veta", "speed", "zomma"):
        assert np.isfinite(getattr(num, f)).all(), f
    assert num.extras["diagnostics"]["measure"] == "Q-model:law:t_trunc"
    assert num.extras["diagnostics"]["model_id"] == "law:t_trunc"
