"""Density of the Heston log return by Fourier inversion (Phase 8 contract §5.1, §5.2 H93-G4 … H93-G6; HP-34).

``heston.log_return_density`` returns p(x) for x = ln(S_T/S_0). Goldens: the oracle's composite Gauss-Legendre
density and its scalar ``quad`` density (paper-form CF), the exact Gaussian at ξ = 0 written in the test (HP-24),
wide-grid mass / mean / variance against the oracle cumulants (never on the plotting grid, HP-34), and the
payoff integral of the density against the Lewis-quad price (H93-G6). R1 holds for pdf over x.

Sources: Phase 8 contract §0.3 H93-4, §5.1, §5.2 H93-G4, H93-G5, H93-G6, H93-G13; ERRATA HP-11, HP-17, HP-24,
HP-34.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston as H
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import heston93 as O

T = O.MARKET["T"]
X = np.array(O.DENSITY_X)


def _p(case):
    return H.HESTON93_TABLE1.replace(**dict(O.CASES[case]))


def _trap(xg, f):
    dx = xg[1] - xg[0]
    return float(dx * (np.sum(f) - 0.5 * (f[0] + f[-1])))


@pytest.mark.replication
@pytest.mark.parametrize("case", O.G4_CASES)
def test_density_matches_the_oracle_at_the_five_points(case):
    res = H.log_return_density(X, T, params=_p(case))
    assert_close(res.pdf, O.density_gl(X, T, O.case_params(case)), atol=1e-9, label=case)
    assert_close(res.pdf, O.GOLDENS["H93-G4"].values[case], atol=1e-9, label=f"{case} stored")
    assert res.measure == "Q-model:heston"
    assert np.all(np.asarray(res.diagnostics["code"]) == "ok")
    assert np.all(np.asarray(res.diagnostics["error_estimate"]) <= 1e-12)


@pytest.mark.replication
def test_density_matches_scalar_quad_of_the_paper_cf():
    for case in ("rho-0.5", "xi0.4"):
        for x in (-0.2, 0.0, 0.2):
            got = H.log_return_density(x, T, params=_p(case)).pdf
            assert_close(got, O.density_quad(x, T, O.case_params(case)), atol=1e-9, label=f"{case} x {x}")


def test_xi0_is_the_exact_gaussian():
    w = O.int_var_mean(2.0, 0.01, 0.01, T)
    xs = np.linspace(-0.6, 0.6, 41)
    exact = np.exp(-0.5 * (xs + 0.5 * w) ** 2 / w) / math.sqrt(2.0 * math.pi * w)
    res = H.log_return_density(xs, T, params=_p("xi0"))
    assert_close(res.pdf, exact, rtol=1e-14, atol=1e-300)
    assert np.all(np.asarray(res.diagnostics["code"]) == "exact_gaussian")
    p0 = H.log_return_density(0.0, T, params=_p("xi0")).pdf
    assert_close(p0, O.GOLDENS["H93-G4"].values["xi0_p0"], rtol=1e-13)


@pytest.mark.parametrize("case,L", O.G5_WIDE)
def test_h93_g5_mass_and_moments_on_a_wide_grid(case, L):
    """At xi 0.4 the CF decays slowly (U ~ 750), so |x| = 2.5 needs ~7.6k nodes: a larger budget is passed."""
    xg = np.linspace(-L, L, 1201)
    res = H.log_return_density(xg, T, params=_p(case), max_nodes=2**14)
    pdf = np.asarray(res.pdf)
    assert np.all(np.asarray(res.diagnostics["code"]) == "ok")
    mass = _trap(xg, pdf)
    mean = _trap(xg, xg * pdf)
    var = _trap(xg, (xg - mean) ** 2 * pdf)
    k = O.cumulants(T, O.case_params(case))
    assert abs(mass - 1.0) < 1e-10, mass
    assert_close(mean, k[0], rtol=1e-9)
    assert_close(var, k[1], rtol=1e-9)


def test_h93_g5_plotting_grid_shortfall_is_documented_not_a_pass():
    """HP-34: on [−0.6, 0.6] the ξ = 0.4 density misses about 2e-5 of mass and 0.17% of variance."""
    xg = np.linspace(-0.6, 0.6, 1201)
    pdf = np.asarray(H.log_return_density(xg, T, params=_p("xi0.4")).pdf)
    mass = _trap(xg, pdf)
    ref = O.trapezoid_moments(T, O.case_params("xi0.4"), 0.6)
    assert_close(mass, ref["mass"], atol=1e-10)
    assert 1.0 - mass > 1e-5                                            # the plotting grid is short
    assert_close(pdf[[0, -1]], [ref["pdf_left"], ref["pdf_right"]], atol=1e-12)


@pytest.mark.replication
@pytest.mark.parametrize("case", ("rho-0.5", "rho0", "rho+0.5"))
def test_h93_g6_payoff_integral_reproduces_the_lewis_price(case):
    m = O.MARKET
    a, L = math.log(m["K"] / m["S"]), 2.5
    gx, gw = np.polynomial.legendre.leggauss(32)
    edges = np.linspace(a, L, 41)                                       # kink-aligned panels
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    x = (mid[:, None] + half[:, None] * gx).ravel()
    w = (half[:, None] * gw).ravel()
    pdf = np.asarray(H.log_return_density(x, T, params=_p(case)).pdf)
    call = math.exp(-m["r"] * T) * float(np.sum((m["S"] * np.exp(x) - m["K"]) * pdf * w))
    ref = O.lewis_call_quad(m["S"], m["K"], T, m["r"], m["q"], O.case_params(case))
    assert_close(call, ref, rtol=1e-8)


def test_carry_shifts_the_density():
    p = _p("rho-0.5")
    r, q = 0.05, 0.02
    shifted = H.log_return_density(X + (r - q) * T, T, params=p, r=r, q=q).pdf
    base = H.log_return_density(X, T, params=p).pdf
    assert_close(shifted, base, atol=1e-11)
    assert_close(shifted, O.density_gl(X + (r - q) * T, T, O.case_params("rho-0.5"), r, q), atol=1e-9)


def test_r1_shapes_and_nan_cells():
    p = H.HESTON93_TABLE1
    s = H.log_return_density(0.0, T, params=p)
    assert isinstance(s.pdf, float) and isinstance(s.x, float)
    assert isinstance(s.diagnostics["error_estimate"], float) and s.diagnostics["code"] == "ok"
    one = H.log_return_density(np.array([0.0]), T, params=p)
    assert one.pdf.shape == (1,) and one.x.shape == (1,)
    two = H.log_return_density(np.array([[-0.1, 0.0, 0.1], [0.05, np.nan, -0.05]]), T, params=p)
    assert two.pdf.shape == (2, 3) and not two.pdf.flags.writeable
    assert math.isnan(two.pdf[1, 1]) and np.isfinite(np.delete(two.pdf.ravel(), 4)).all()
    codes = np.asarray(two.diagnostics["code"])
    assert codes.shape == (2, 3) and codes[1, 1] == "nan_input" and codes[0, 0] == "ok"
    assert_close(two.pdf[0], H.log_return_density(np.array([-0.1, 0.0, 0.1]), T, params=p).pdf, atol=1e-13)
    lst = H.log_return_density([-0.1, 0.1], T, params=p)
    assert lst.pdf.shape == (2,)


def test_diagnostics_and_tail_values_are_reported_not_clipped():
    p = _p("rho-0.5")
    xg = np.linspace(-1.5, 1.5, 301)
    res = H.log_return_density(xg, T, params=p)
    d = res.diagnostics
    assert d["min_pdf"] == float(np.min(res.pdf))
    assert d["U"] > 0 and d["n_nodes"] > 0
    assert abs(complex(O.cf_log_return(d["U"], T, O.case_params("rho-0.5")))) <= 1e-12
    assert np.min(res.pdf) > -1e-12                                     # tiny negatives allowed, never clipped
    assert np.asarray(d["error_estimate"]).shape == xg.shape


def test_default_budget_covers_the_figure_range_and_refuses_beyond():
    """xi 0.4: the default 4096 nodes cover |x| <= 1.3 (all figure grids); |x| = 2.5 is NaN, never a guess,
    and only that cell is NaN (R3-HV-02)."""
    res = H.log_return_density(np.array([-1.3, 0.0, 1.3]), T, params=_p("xi0.4"))
    assert np.all(np.asarray(res.diagnostics["code"]) == "ok") and res.diagnostics["n_nodes"] <= 4096
    res = H.log_return_density(np.array([0.0, 2.5]), T, params=_p("xi0.4"))
    codes = np.asarray(res.diagnostics["code"])
    assert codes[1] == "max_nodes" and np.isnan(res.pdf[1])              # only the unresolved cell (R3-HV-02)
    assert codes[0] == "ok"
    assert_close(res.pdf[0], O.GOLDENS["H93-G4"].values["xi0.4"][2], atol=1e-9, label="p(0) beside x=2.5")


def test_node_budget_exhausted_gives_nan_and_a_code():
    res = H.log_return_density(np.array([0.0, 1.0]), T, params=_p("xi0.4"), max_nodes=64)
    codes = np.asarray(res.diagnostics["code"])
    assert np.all(np.isnan(res.pdf)) and np.all(codes == "max_nodes")
