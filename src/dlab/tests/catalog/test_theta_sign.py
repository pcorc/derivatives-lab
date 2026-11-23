"""Theta sign and definition, engine by engine (IMPLEMENTATION_PLAN §4 Phase 1: "a theta-sign test
per engine (q=0 call or -dV/dT by FD)"; bug catalog #8).

Convention (docs/conventions.md §2; ERRATA BS-03): ``theta = dV/dt`` per calendar year, equal to
``-dV/dT`` where T is time to expiry. It is the trader's theta, negative for a long vanilla in
normal conditions, and it is not -w2. For every engine:

(a) a q = 0 European call has theta < 0. For Monte Carlo the statement is statistical: theta plus
    a Bonferroni z times its reported SE is still < 0.
(b) theta equals -dV/dT computed by a finite difference of the engine's OWN price, for a q = 0
    call and a q = 3% put (American for BAW/BjS, which price nothing else). The reference is a
    Richardson-extrapolated central difference (steps h = 5e-3 T and 2h, error O(h^4)). That
    stencil differs from every engine's internal one, so the bumped engines (LR, BAW, BjS,
    Merton, Heston) are not compared with themselves.

Tolerances (absolute, per year, at S = K = 100):
* closed form: 1e-7;
* bumped engines: 2e-5, which covers the O(h^2) bias of their h = 1e-3 T stencils (about 6e-7);
* grid-read theta (CRR tree, CN finite differences): 2e-3, for their O(1/n) and O(dt^2 + dx^2)
  read-off error (measured 8e-4);
* Monte Carlo: the same seed and no control variate make -(V(T+h) - V(T-h))/2h a
  common-random-number difference of the same paths, so it must match the reported theta within
  one reported theta SE. It is also checked against the closed-form theta within a Bonferroni
  z band.

Sources: docs/conventions.md §2; ERRATA BS-03, MS-21 (a positive put theta is legitimate), MS-23
(theta steps never cross expiry); docs/option-pricing-models.md §12 #8.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.models import approximations as apx
from dlab.models import binomial, heston, merton
from dlab.models import black_scholes as bs
from dlab.models import finite_difference as fdm
from dlab.models import monte_carlo as mc
from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.25
_MC_KW = dict(n_paths=200_000, antithetic=True, control_variate=False, seed=20261123)
_MERTON = dict(lam=0.5, mu_j=-0.1, delta=0.15)
_HESTON = dict(kappa=2.0, theta=0.0625, xi=0.5, rho=-0.7, v0=0.0625)


def _bs_theta(T_, q, right):
    """Closed-form dV/dt per calendar year (written here, independent of dlab)."""
    w = 1.0 if right == "call" else -1.0
    v = SIG * math.sqrt(T_)
    d1 = (math.log(S / K) + (R - q) * T_) / v + 0.5 * v
    d2 = d1 - v
    return (-S * math.exp(-q * T_) * norm.pdf(d1) * SIG / (2.0 * math.sqrt(T_))
            + w * (q * S * math.exp(-q * T_) * norm.cdf(w * d1)
                   - R * K * math.exp(-R * T_) * norm.cdf(w * d2)))


# engine -> pricer(T, q, right, greeks) and the absolute tolerance for (b)
ENGINES = {
    "black_scholes": (lambda T_, q, rt, g: bs.price(S, K, T_, R, SIG, q, right=rt, greeks=g),
                      1e-7),
    "binomial_crr": (lambda T_, q, rt, g: binomial.price(S, K, T_, R, SIG, q, rt, steps=501,
                                                         method="crr", greeks=g), 2e-3),
    "binomial_lr": (lambda T_, q, rt, g: binomial.price(S, K, T_, R, SIG, q, rt, steps=201,
                                                        method="lr", greeks=g), 2e-5),
    "finite_difference_cn": (lambda T_, q, rt, g: fdm.price(S, K, T_, R, SIG, q, rt, n_space=401,
                                                            n_time=200, scheme="crank_nicolson",
                                                            greeks=g), 2e-3),
    "monte_carlo": (lambda T_, q, rt, g: mc.price(S, K, T_, R, SIG, q, rt, greeks=g, **_MC_KW),
                    None),
    "baw": (lambda T_, q, rt, g: apx.price(S, K, T_, R, SIG, q, rt, method="baw", greeks=g),
            2e-5),
    "bjs": (lambda T_, q, rt, g: apx.price(S, K, T_, R, SIG, q, rt, method="bjs", greeks=g),
            2e-5),
    "merton": (lambda T_, q, rt, g: merton.price(S, K, T_, R, SIG, q, rt, greeks=g, **_MERTON),
               2e-5),
    "heston": (lambda T_, q, rt, g: heston.price(S, K, T_, R, q, rt, greeks=g, **_HESTON),
               2e-5),
}
CELLS = [("call", 0.0), ("put", 0.03)]


def _px(res) -> float:
    return float(np.asarray(res.price).ravel()[0])


@pytest.mark.invariant
@pytest.mark.parametrize("engine", list(ENGINES))
def test_q0_call_theta_is_negative(engine):
    """(a) A long q = 0 call loses value with calendar time: theta = dV/dt < 0 (BS-03)."""
    f, _ = ENGINES[engine]
    res = f(T, 0.0, "call", True)
    th = float(res.greeks.theta)
    if engine == "monte_carlo":
        se = res.diagnostics["greeks_stderr"]["theta"]
        assert th + bonferroni_z(len(ENGINES)) * se < 0.0, (th, se)
    else:
        assert th < 0.0, f"{engine}: q=0 call theta {th} is not negative"


@pytest.mark.crossval
@pytest.mark.parametrize("right,q", CELLS, ids=[f"{r}-q{q}" for r, q in CELLS])
@pytest.mark.parametrize("engine", list(ENGINES))
def test_theta_equals_minus_dV_dT_of_own_price(engine, right, q):
    """(b) The reported theta is -dV/dT of the engine's own price (a sign or units slip, e.g.
    +dV/dT or per-day scaling, fails by a factor of -1 or 365)."""
    f, atol = ENGINES[engine]
    res = f(T, q, right, True)
    th = float(res.greeks.theta)
    h = 5e-3 * T

    def d(step):  # -dV/dT by a central difference of the engine's price
        return -(_px(f(T + step, q, right, False)) - _px(f(T - step, q, right, False))) / (2 * step)

    if engine == "monte_carlo":
        se = res.diagnostics["greeks_stderr"]["theta"]
        assert abs(th - d(h)) <= se, f"MC theta {th} vs CRN -dV/dT {d(h)} (se {se:.3e})"
        assert_mc_within(th, se, _bs_theta(T, q, right), n_tests=2 * len(CELLS),
                         label=f"MC theta {right} vs closed form")
    else:
        ref = (4.0 * d(h) - d(2.0 * h)) / 3.0  # Richardson: O(h^4)
        assert_close(th, ref, atol=atol, label=f"{engine} {right} q={q}: theta vs -dV/dT")
    if engine == "black_scholes":
        assert_close(th, _bs_theta(T, q, right), atol=1e-10, label="BS theta vs closed form")
