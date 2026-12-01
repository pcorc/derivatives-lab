"""M04: projected SOR (PSOR) for the American LCP of the theta-scheme FDM (catalog MS.C14).

``finite_difference.price(..., american_solver="psor")`` solves, at every time step, the linear
complementarity problem M v >= f, v >= g, (M v - f)'(v - g) = 0 with M = I - th dt A the
tridiagonal theta-scheme matrix, instead of projecting the linear solve onto the payoff.

Validation (IMPLEMENTATION_PLAN §5 tiers):
- T0 invariant: the LCP holds at every step of a small grid, recomputed by an independent dense
  oracle (``dlab.tests._m04_oracle.theta_lcp``) from the slices the solver returns; the
  projection fails the same check (the test discriminates).
- T2 cross-method: PSOR agrees with an American CRR lattice (``dlab.models.binomial``, mean of
  N and N + 1 steps) within the grid error.
- Convergence: CN + Rannacher with PSOR converges at second order in time (loglog slope of
  successive-refinement differences at a fixed space grid) when the exercise boundary starts
  away from the strike (put with q > r), the projection at first order; with the boundary
  starting at the strike (put, r > q) uniform steps reduce PSOR to order ~1.3 (documented
  limitation, still above the projection); PSOR and projection differ by at most the
  projection's first-order splitting error.
- Contract: European style ignores the solver; the default output equals an explicit
  ``american_solver="projection"``; the new keywords are validated; non-convergence is NaN
  plus a diagnostic.

Goldens: the dense LCP oracle (written from the PDE, not the engine), the CRR lattice, and the
deterministic sigma -> 0 put wall (K - S)^+ for q = 0 < r; never the code under test.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import binomial
from dlab.models import finite_difference as fdm
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.tests._m04_oracle.theta_lcp import complementarity, lcp_step, natural_residual

PUT = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3, q=0.0, right="put", style="american")


# ---------------------------------------------------------------------------------------------
# T0: the LCP holds at every step (independent dense recomputation)
# ---------------------------------------------------------------------------------------------

def _slices(solver, n_steps, n_space=41, dt=0.05, half=1.5, S=100.0, K=100.0, r=0.05, q=0.0,
            sigma=0.3):
    """Full grids after 1..n_steps steps of one march (same x grid and dt for every count)."""
    out = []
    dx = None
    for m in range(1, n_steps + 1):
        kw = {}
        if solver == "psor":
            kw["psor"] = fdm._psor_settings(1e-12, None, 2000, S, np.array([K]))
        V, _, dx = fdm._solve(S, np.array([K]), m * dt, r, sigma, q, "put", True, n_space, m,
                              0.5, True, half, **kw)
        out.append(V[:, 0].copy())
    x = np.linspace(math.log(S) - half, math.log(S) + half, n_space)
    return x, dx, out


@pytest.mark.invariant
def test_psor_lcp_holds_at_every_step():
    K, r, q, sigma, dt = 100.0, 0.05, 0.0, 0.3, 0.05
    x, dx, sl = _slices("psor", 6)
    Sx = np.exp(x)
    payoff = np.maximum(K - Sx, 0.0)
    prev = payoff
    active_steps = 0
    for m, v in enumerate(sl):
        th = 1.0 if m < 2 else 0.5          # Rannacher: the first two steps fully implicit
        # walls: deterministic American put value (K - S)^+ for q = 0 < r (oracle docstring)
        assert_close(v[0], max(K - Sx[0], 0.0), atol=1e-9, label=f"lower wall step {m + 1}")
        assert_close(v[-1], 0.0, atol=1e-9, label=f"upper wall step {m + 1}")
        M, f = lcp_step(prev, v[0], v[-1], dx, dt, r, q, sigma, th)
        g = payoff[1:-1]
        w_min, slack_min, comp = complementarity(M, f, v[1:-1], g)
        assert natural_residual(M, f, v[1:-1], g) < 1e-9, f"step {m + 1}"
        assert w_min > -1e-9 and slack_min > -1e-12 and comp < 1e-8, (m, w_min, slack_min, comp)
        active = np.abs(v[1:-1] - g) < 1e-12
        active_steps += bool(active.any())
        prev = v
    assert active_steps == len(sl)  # the exercise constraint binds at every step: a real test


@pytest.mark.invariant
def test_projection_violates_the_lcp_on_the_same_grid():
    """The check above discriminates: projected linear solves are not LCP solutions."""
    K, r, q, sigma, dt = 100.0, 0.05, 0.0, 0.3, 0.05
    x, dx, sl = _slices("projection", 6)
    payoff = np.maximum(K - np.exp(x), 0.0)
    prev, worst = payoff, 0.0
    for m, v in enumerate(sl):
        M, f = lcp_step(prev, v[0], v[-1], dx, dt, r, q, sigma, 1.0 if m < 2 else 0.5)
        worst = max(worst, natural_residual(M, f, v[1:-1], payoff[1:-1]))
        prev = v
    assert worst > 1e-4


def test_psor_diagnostics_report_convergence():
    res = fdm.price(**PUT, n_space=201, n_time=100, american_solver="psor")
    d = res.diagnostics
    assert d["american_solver"] == "psor"
    assert d["psor_status"] == "converged"
    assert 1 <= d["psor_iterations_max"] <= d["psor_max_iter"]
    assert 1.0 <= d["psor_iterations_mean"] <= d["psor_iterations_max"]
    assert 0.0 < d["psor_omega"] < 2.0
    tol_abs = d["psor_tol"] * 100.0
    assert d["psor_residual"] <= tol_abs
    # the engine's own LCP residuals are small next to the price scale
    assert d["psor_lcp_residual"] < 1e3 * tol_abs
    assert d["psor_complementarity"] < 1e3 * tol_abs * 100.0
    assert math.isfinite(res.price)


# ---------------------------------------------------------------------------------------------
# T2: agreement with the CRR lattice
# ---------------------------------------------------------------------------------------------

def _crr(n, **kw):
    a = binomial.price(**kw, steps=n, method="crr").price
    b = binomial.price(**kw, steps=n + 1, method="crr").price
    return 0.5 * (a + b)


@pytest.mark.crossval
@pytest.mark.parametrize("case", [
    dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3, q=0.0, right="put"),
    dict(S=90.0, K=100.0, T=0.5, r=0.08, sigma=0.2, q=0.02, right="put"),
    dict(S=110.0, K=100.0, T=1.0, r=0.02, sigma=0.25, q=0.08, right="call"),
])
def test_psor_agrees_with_crr(case):
    ref = _crr(4000, **case, style="american")
    coarse = fdm.price(**case, style="american", n_space=401, n_time=200,
                       american_solver="psor").price
    fine = fdm.price(**case, style="american", n_space=801, n_time=400,
                     american_solver="psor").price
    # grid error estimated from the refinement (second order: coarse error ~ 4/3 |coarse - fine|)
    grid_err = abs(coarse - fine)
    assert_close(fine, ref, atol=grid_err + 2e-4, label=f"psor vs CRR {case}")
    assert_close(coarse, ref, atol=2.0 * grid_err + 2e-4, label=f"coarse psor vs CRR {case}")


# ---------------------------------------------------------------------------------------------
# convergence in time: PSOR second order, projection first order
# ---------------------------------------------------------------------------------------------

def _ladder(solver, ns, n_space=401, case=None):
    case = PUT if case is None else dict(case, style="american")
    return np.array([fdm.price(**case, n_space=n_space, n_time=int(n),
                               american_solver=solver).price for n in ns])


# a put whose exercise boundary starts at r K / q = 75 < K at expiry (q > r > 0), away from the
# payoff kink: early-exercise premium ~0.08 at S = 85, so the LCP matters
SMOOTH_PUT = dict(S=85.0, K=100.0, T=1.0, r=0.06, sigma=0.2, q=0.08, right="put")
NS = np.array([25, 50, 100, 200, 400])


def _orders(case):
    d_psor = np.abs(np.diff(_ladder("psor", NS, case=case)))
    d_proj = np.abs(np.diff(_ladder("projection", NS, case=case)))
    dts = 1.0 / NS[:-1]
    return loglog_slope(dts, d_psor), loglog_slope(dts, d_proj), d_psor, d_proj


def test_psor_second_order_in_time_projection_first_order():
    """Successive-refinement differences at a fixed 401-node space grid (the space error
    cancels). Measured: PSOR 2.00 / 1.99 / 1.99 / 2.00 local orders, projection 1.52 / 1.36 /
    1.22 / 1.13, tending to its first order."""
    s_psor, s_proj, d_psor, d_proj = _orders(SMOOTH_PUT)
    assert 1.85 <= s_psor <= 2.2, (s_psor, d_psor)
    assert s_proj <= 1.5, (s_proj, d_proj)
    last = math.log2(d_proj[-2] / d_proj[-1])     # the projection's finest local order
    assert 0.9 <= last <= 1.3, d_proj


def test_order_reduction_when_the_boundary_starts_at_the_strike():
    """Documented limitation: with uniform time steps and the exercise boundary starting AT the
    strike (put, r > q), the free-boundary singularity at expiry caps PSOR + CN + Rannacher at
    order ~1.3 (measured 1.38 / 1.31 / 1.34 / 1.28), still above the projection (~1.05-1.1)."""
    s_psor, s_proj, d_psor, d_proj = _orders(PUT)
    assert 1.15 <= s_psor <= 1.6, (s_psor, d_psor)
    assert 0.9 <= s_proj <= 1.25, (s_proj, d_proj)
    assert s_psor > s_proj + 0.15


def test_psor_minus_projection_within_splitting_error():
    """|psor(N) - proj(N)| is bounded by the projection's first-order splitting error, estimated
    from its own refinement |proj(N) - proj(2N)| (first order: error(N) ~ that difference)."""
    gaps = []
    for n in (50, 100, 200):
        p_n, p_2n = _ladder("projection", [n, 2 * n])
        s_n = _ladder("psor", [n])[0]
        split = abs(p_n - p_2n)
        assert abs(s_n - p_n) <= 1.5 * split + 1e-6, (n, s_n, p_n, p_2n)
        gaps.append(abs(s_n - p_n))
    # the gap itself shrinks at first order, like the projection's error
    assert 0.7 <= loglog_slope([1 / 50, 1 / 100, 1 / 200], gaps) <= 1.4, gaps


# ---------------------------------------------------------------------------------------------
# contract: European ignores the solver, default unchanged, validation, non-convergence
# ---------------------------------------------------------------------------------------------

def test_european_ignores_solver():
    kw = dict(S=100.0, K=np.array([90.0, 100.0, 110.0]), T=1.0, r=0.05, sigma=0.2, q=0.01,
              right="put", style="european", n_space=201, n_time=100)
    a = fdm.price(**kw)
    b = fdm.price(**kw, american_solver="psor", psor_tol=1e-6, psor_max_iter=1)
    assert_close(b.price, a.price, atol=1e-15, label="european psor")
    assert "american_solver" not in b.diagnostics
    assert a.diagnostics.keys() == b.diagnostics.keys()


@pytest.mark.parametrize("greeks", [False, True])
def test_default_equals_explicit_projection(greeks):
    kw = dict(PUT, K=np.array([90.0, 100.0, 120.0]), greeks=greeks)
    a = fdm.price(**kw)
    b = fdm.price(**kw, american_solver="projection")
    assert_close(b.price, a.price, atol=1e-15, label="price")
    if greeks:
        for f in ("delta", "gamma", "theta", "vega", "rho"):
            assert_close(getattr(b.greeks, f), getattr(a.greeks, f), atol=1e-15, label=f)
    assert a.diagnostics.keys() == b.diagnostics.keys()
    assert "american_solver" not in a.diagnostics
    assert a.measure == b.measure == "Q"
    assert a.model_id == b.model_id == "finite_difference:crank_nicolson"


def test_psor_with_greeks_and_chain():
    ks = (90.0, 100.0, 110.0)
    res = fdm.price(**dict(PUT, K=np.array(ks)), n_space=401, n_time=200,
                    american_solver="psor", greeks=True)
    assert np.all(np.isfinite(res.price))
    ref = np.array([_crr(2000, **dict(PUT, K=k)) for k in ks])
    assert_close(res.price, ref, atol=5e-3, label="chain")
    assert np.all(res.greeks.delta < 0) and np.all(res.greeks.gamma > 0)
    assert np.all(np.isfinite(res.greeks.vega)) and np.all(np.isfinite(res.greeks.rho))


@pytest.mark.parametrize("scheme", ["implicit", "explicit"])
def test_psor_other_schemes(scheme):
    n_time = 400 if scheme == "implicit" else 2000
    res = fdm.price(**PUT, n_space=201, n_time=n_time, scheme=scheme, american_solver="psor")
    assert res.diagnostics["psor_status"] == "converged"
    assert_close(res.price, _crr(2000, **PUT), atol=2e-2, label=scheme)


@pytest.mark.parametrize("kw, msg", [
    (dict(american_solver="lcp"), "american_solver"),
    (dict(american_solver=None), "american_solver"),
    (dict(psor_tol=0.0), "psor_tol"),
    (dict(psor_tol=-1e-8), "psor_tol"),
    (dict(psor_tol=float("nan")), "psor_tol"),
    (dict(psor_tol=float("inf")), "psor_tol"),
    (dict(psor_tol="1e-8"), "psor_tol"),
    (dict(psor_tol=True), "psor_tol"),
    (dict(psor_omega=0.0), "psor_omega"),
    (dict(psor_omega=2.0), "psor_omega"),
    (dict(psor_omega=float("nan")), "psor_omega"),
    (dict(psor_omega="1.5"), "psor_omega"),
    (dict(psor_max_iter=0), "psor_max_iter"),
    (dict(psor_max_iter=2.5), "psor_max_iter"),
    (dict(psor_max_iter=True), "psor_max_iter"),
])
@pytest.mark.parametrize("style", ["american", "european"])
def test_new_keyword_validation(kw, msg, style):
    with pytest.raises(ValueError, match=msg):
        fdm.price(**dict(PUT, style=style), n_space=51, n_time=10, **kw)


def test_nonconvergence_is_nan_with_diagnostic():
    res = fdm.price(**dict(PUT, K=np.array([90.0, 100.0])), n_space=201, n_time=50,
                    american_solver="psor", psor_tol=1e-15, psor_max_iter=1, psor_omega=1.0)
    d = res.diagnostics
    assert np.all(np.isnan(res.price))
    assert d["psor_status"].startswith("not converged")
    assert "psor" in d["error"] and "psor_max_iter" in d["error"]


def test_user_omega_is_used_and_reported():
    a = fdm.price(**PUT, n_space=201, n_time=100, american_solver="psor", psor_omega=1.0)
    b = fdm.price(**PUT, n_space=201, n_time=100, american_solver="psor")
    assert_close(a.diagnostics["psor_omega"], 1.0, atol=1e-15)
    assert b.diagnostics["psor_omega"] > 1.0
    # the LCP solution does not depend on the relaxation factor
    assert_close(a.price, b.price, atol=1e-7, label="omega independence")


def test_psor_auto_grid_and_boundary_diagnostics():
    res = fdm.price(**PUT, american_solver="psor")
    ref = _crr(4000, **PUT)
    proj = fdm.price(**PUT).price
    # automatic 401 x 200 grid: measured PSOR -2.1e-3, projection -4.9e-3 vs CRR-4000/4001
    assert_close(res.price, ref, atol=3e-3, label="auto grid")
    assert abs(res.price - ref) < abs(proj - ref)
    curve = res.diagnostics["exercise_boundary_curve"]
    s_star = np.asarray(curve["S_star"])
    assert np.isfinite(s_star[0]) and s_star[0] < 100.0


@pytest.mark.parametrize("omega", [0.05, 0.3, 1.0, 1.6])
def test_stopping_rule_is_honest_for_under_relaxation(omega):
    """Regression (review): with omega < 1 every update is omega times the Gauss-Seidel
    correction, so "max |update| <= tol" stopped far from the LCP solution (measured at
    omega = 0.05: price error ~300 tol_abs while reporting "converged"). The rule now compares
    max |update| / min(omega, 1) with tol_abs. Reference: the same grid solved to
    psor_tol = 1e-15 (a property of the LCP, not of the omega chosen)."""
    kw = dict(PUT, n_space=201, n_time=100, american_solver="psor")
    ref = fdm.price(**kw, psor_tol=1e-15, psor_max_iter=10**6).price
    res = fdm.price(**kw, psor_omega=omega, psor_max_iter=10**5)
    assert res.diagnostics["psor_status"] == "converged"
    tol_abs = fdm._PSOR_TOL * 100.0
    # measured after the fix: 21 / 16 / 4.4 / <1 tol_abs (per-step errors accumulate over 100
    # steps); before it 300 / 49 at omega 0.05 / 0.3
    assert_close(res.price, ref, atol=40.0 * tol_abs, label=f"omega {omega}")
