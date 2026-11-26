"""Law-pricer accuracy (contract DL4, §4.4 rows "GV-28 deep OTM" and "truncated-t prices (T3)"; ERRATA GV-22,
GV-28).

* GV-28: the Normal law against the accurate deep-OTM Black-Scholes oracle (``_p6_oracle.distributions.bs_otm``,
  ``log_ndtr`` · ``expm1``) on the reader's strike ladder (linspace(30, 300, 541) at M0) and on a geometric
  ladder down to OTM prices of ~1e-300·F: relative error ≤ 1e-10 for every OTM price ≥ 1e-14·F (the library
  integrates the OTM side directly with strike-relative limits). The reader's absolute-limit evidence
  (``gv28_ladder``) shows what an absolute rule would have produced.
* T3: truncated-t prices at M0 (calls K 80 / 100 / 120, ν 3 / 4 / 5, c 10) against the oracle's two
  independent methods computed in the test (adaptive quadrature ``law_price_quad`` and the composite
  40-node GL pricer ``trunc_t_gl_price``) and the stored goldens; 1e-9 absolute (measured ~3e-14).
* The Laplace quadrature against its closed form, and the mixture against ``dlab.models.merton``, on wide
  strike ladders (relative on the OTM side).

Sources: Phase 6 interface contract §0.3 DL4, §4.2, §4.4, Appendix A ("GV-28 deep OTM", "truncated-t prices");
SPEC_GREEKS §6 A9; ERRATA GV-22, GV-28.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT
from dlab.distributions.pricing import law_price
from dlab.models import merton
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

M0 = OD.M0
S0, T0, R0, Q0, SIG0 = M0["S"], M0["T"], M0["r"], M0["q"], M0["sigma"]
F0 = S0 * math.exp((R0 - Q0) * T0)
TT = OD.GOLDENS["truncated-t prices, U9 table"]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _otm(law, K, method="auto"):
    rights = np.where(K >= F0, "call", "put")
    return np.asarray(law_price(S0, K, T0, R0, SIG0, Q0, rights, law=law, method=method).price)


@pytest.mark.replication
def test_gv28_normal_law_deep_otm_relative_accuracy_on_the_reader_ladder():
    """[Corrected GV-28] linspace(30, 300, 541): relative error ≤ 1e-10 for every OTM price ≥ 1e-14·F; the
    absolute rule z_hi = s + 8.5 of the reader would have given 1.7e-4 there and 100% at K 30."""
    K = np.linspace(30.0, 300.0, 541)
    ref = np.array([OD.bs_otm(S0, k, T0, R0, SIG0, Q0) for k in K])
    got = _otm(Normal(), K)
    sel = ref >= 1e-14 * F0
    assert sel.sum() == OD.GOLDENS["GV-28 deep OTM"].values["counts"][1e-14]
    assert_close(got[sel], ref[sel], rtol=1e-10, label="OTM >= 1e-14 F")
    assert_close(got, ref, rtol=1e-9, atol=1e-300, label="whole ladder (down to 3.9e-20 F)")
    evid = OD.gv28_ladder()
    assert evid["absolute"][1e-14] > 1e-5 and evid["absolute"][1e-300] > 0.99
    assert evid["relative"][1e-300] < 1e-11


@pytest.mark.replication
def test_gv28_normal_law_geometric_ladder_to_the_float_floor():
    """Strikes K/F ∈ [e^{−6}, e^{8}]: relative error ≤ 1e-10 for OTM ≥ 1e-14·F, and every OTM price, down to
    ~1e-300·F, within 1e-8 relative of the oracle (the integrand keeps its relative accuracy)."""
    K = F0 * np.exp(np.linspace(-6.0, 8.0, 141))
    ref = np.array([OD.bs_otm(S0, k, T0, R0, SIG0, Q0) for k in K])
    got = _otm(Normal(), K)
    sel = ref >= 1e-14 * F0
    assert_close(got[sel], ref[sel], rtol=1e-10)
    live = ref > 1e-300
    assert_close(got[live], ref[live], rtol=1e-8, label="every OTM above 1e-300")
    assert np.all(got >= 0.0)


@pytest.mark.replication
@pytest.mark.parametrize("nu", (3.0, 4.0, 5.0))
def test_truncated_t_prices_against_two_oracle_methods(nu):
    """T3: calls K 80 / 100 / 120 at M0, c 10, against the oracle's adaptive quadrature and its composite-GL
    pricer (both computed in the test) and the stored goldens, 1e-9 absolute."""
    law = TruncatedStudentT(nu=nu)
    K = np.array([80.0, 100.0, 120.0])
    got = law_price(S0, K, T0, R0, SIG0, Q0, "call", law=law).price
    orc = OD.TruncTZ(nu)
    gl = OD.trunc_t_gl_setup(nu)
    ref_q = [OD.law_price_quad(orc, S0, k, T0, R0, SIG0, Q0, "call") for k in K]
    ref_gl = [OD.trunc_t_gl_price(gl, S0, k, T0, R0, SIG0, Q0, "call") for k in K]
    assert_close(got, ref_q, atol=1e-9, label="vs adaptive quadrature")
    assert_close(got, ref_gl, atol=1e-9, label="vs composite GL")
    assert_close(got, TT.values["m0_calls"][nu], atol=1e-9, label="stored golden")
    assert_close(got, ref_q, rtol=1e-12, label="(measured tighter)")
    puts = law_price(S0, K, T0, R0, SIG0, Q0, "put", law=law).price
    ref_p = [OD.trunc_t_gl_price(gl, S0, k, T0, R0, SIG0, Q0, "put") for k in K]
    assert_close(puts, ref_p, atol=1e-9, label="puts vs composite GL")


def test_truncated_t_prices_beyond_the_support_are_exactly_zero():
    """A call whose strike lies beyond the support (z_k > c) has an empty payoff region: price 0 exactly (the
    smile then masks it as ``below_price_floor``); the put there is DF(K − F) exactly by parity."""
    law = TruncatedStudentT(nu=4.0)
    res = law_price(S0, [500.0, 1000.0], T0, R0, SIG0, Q0, "call", law=law)
    assert_close(res.price, [0.0, 0.0], atol=1e-300)
    assert_close(res.diagnostics["n_nodes"], [0, 0], atol=0.5)
    put = law_price(S0, 500.0, T0, R0, SIG0, Q0, "put", law=law).price
    assert_close(put, math.exp(-R0 * T0) * (500.0 - F0), rtol=1e-14)
    low = law_price(S0, 20.0, T0, R0, SIG0, Q0, "put", law=law).price     # z_k < −c
    assert_close(low, 0.0, atol=1e-300)


def test_laplace_quadrature_matches_the_closed_form_on_a_wide_ladder():
    """Relative agreement of the OTM prices (quadrature vs the compact closed form) for K/F ∈ [e^{−3}, e^{4}]."""
    K = F0 * np.exp(np.linspace(-3.0, 4.0, 57))
    cf = _otm(Laplace(), K, "closed_form")
    qd = _otm(Laplace(), K, "quad")
    ref = [OD.laplace_price(S0, k, T0, R0, SIG0, Q0, "call" if k >= F0 else "put") for k in K]
    assert_close(cf, ref, rtol=1e-12, atol=1e-300, label="closed form vs oracle compact form")
    assert_close(qd, cf, rtol=1e-11, atol=1e-300, label="quadrature vs closed form")


def test_mixture_matches_merton_on_a_wide_ladder():
    """The standardized mixture at σ_total against ``dlab.models.merton`` (independent series) on the OTM side,
    relative 1e-10 for OTM ≥ 1e-12·F."""
    law = PoissonNormalMixture.from_merton(1.0, -0.05, 0.1, 0.2, 0.5)
    K = F0 * np.exp(np.linspace(-1.5, 1.5, 61))
    rights = np.where(K >= F0, "call", "put")
    got = law_price(S0, K, T0, R0, law.sigma_total, Q0, rights, law=law).price
    ref = np.array([merton.price(S0, k, T0, R0, 0.2, Q0, rt, lam=1.0, mu_j=-0.05, delta=0.1).price
                    for k, rt in zip(K, rights)])
    sel = ref >= 1e-12 * F0
    assert sel.sum() > 50
    assert_close(got[sel], ref[sel], rtol=1e-10)


def test_mixture_second_pass_recovers_cells_whose_tail_check_fails(monkeypatch):
    """The mixture's cheap first pass (strike-relative width from components of weight ≥ 1e-6) never decides a
    price on its own: with an artificially narrow first pass (weight ≥ 0.9) most deep cells fail the exact tail
    check, are re-integrated with the conservative width, and reproduce the default prices (rel 1e-12)."""
    from dlab.distributions import pricing as P

    law = PoissonNormalMixture.from_merton(1.0, -0.05, 0.1, 0.2, 0.5)
    K = np.geomspace(5.0, 2000.0, 80)
    base = law_price(S0, K, T0, R0, SIG0, Q0, law=law).price
    sizes = []
    real = P._integrate

    def spy(*args, **kwargs):
        sizes.append(args[1].size)
        return real(*args, **kwargs)

    monkeypatch.setattr(P, "_integrate", spy)
    monkeypatch.setattr(P, "_TIGHT_WEIGHT", 0.9)
    alt = law_price(S0, K, T0, R0, SIG0, Q0, law=law)
    assert len(sizes) == 2 and sizes[0] == 80 and 0 < sizes[1] < 80
    assert alt.diagnostics["n_tail_bound_exceeded"] == 0
    assert_close(alt.price, base, rtol=1e-12, atol=1e-300)
