"""Independent oracles for the Andersen (2008) QE Heston tests (catalog MS.C20).

TEST ORACLE: does not import ``dlab.models``. Contents:

* ``cir_conditional_moments`` - exact conditional mean and variance of the CIR variance
  dv = kappa (theta - v) dt + xi sqrt(v) dW given v_t (Cox, Ingersoll and Ross 1985; Andersen 2008,
  eqs. 17-18):

      E[v_{t+h} | v_t]   = theta + (v_t - theta) e^{-kappa h}
      Var[v_{t+h} | v_t] = v_t xi^2 e^{-kappa h} (1 - e^{-kappa h}) / kappa
                           + theta xi^2 (1 - e^{-kappa h})^2 / (2 kappa)

  Cross-checked here against the scaled noncentral chi-square law of v_{t+h}
  (scipy.stats.ncx2 moments): v_{t+h} = c X, c = xi^2 (1 - e^{-kappa h}) / (4 kappa),
  X ~ ncx2(df = 4 kappa theta / xi^2, nc = v_t e^{-kappa h} / c).

* ``full_truncation_euler_reference`` - a plain re-implementation of the library's pre-M04 default
  Heston Monte Carlo (full-truncation Euler, same draw order: Z_s then Z_perp per step). Used to pin
  that ``price_mc(..., scheme="full_truncation")`` (the default) is unchanged.

* ``qe_exp_moment`` - E[exp(c v')] for a QE variance draw v' by numerical integration (scipy.integrate.quad)
  over the branch law: v' = a (b + Z)^2 with Z ~ N(0, 1) (quadratic branch), or the mixture of an atom
  p at 0 and an exponential with rate beta (exponential branch; Andersen 2008, eqs. 23-25). Used to check
  the closed-form martingale-corrected K0* (Andersen 2008, section 4.3.1) without re-using its formula.

* ``ANDERSEN_CASES`` - the three test cases of Andersen (2008), section 6 (S0 = 100, r = q = 0,
  v0 = theta, strikes 70 / 100 / 140). The tests use the Heston CF price (``dlab.models.heston.price``,
  independent of the Monte Carlo under test) as truth. For orientation only (not a golden; transcription
  not re-checked against the paper's PDF): the commonly quoted Case I reference prices
  35.8498 / 13.0847 / 0.2958 agree with the library CF (35.84977 / 13.08467 / 0.29577) to 4 decimals.

Sources: Andersen (2008) "Simple and efficient simulation of the Heston stochastic volatility
model", J. Comput. Finance 11(3), eqs. 17-18 and section 6; Cox, Ingersoll, Ross (1985).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate
from scipy.stats import ncx2

ANDERSEN_CASES = {
    "case_I": dict(kappa=0.5, theta=0.04, xi=1.0, rho=-0.9, v0=0.04, T=10.0),
    "case_II": dict(kappa=0.3, theta=0.04, xi=0.9, rho=-0.5, v0=0.04, T=15.0),
    "case_III": dict(kappa=1.0, theta=0.09, xi=1.0, rho=-0.3, v0=0.09, T=5.0),
}
ANDERSEN_STRIKES = (70.0, 100.0, 140.0)


def cir_conditional_moments(v, kappa, theta, xi, h):
    """(mean, variance) of v_{t+h} given v_t = v for the CIR process (closed form)."""
    e = math.exp(-kappa * h)
    mean = theta + (v - theta) * e
    var = v * xi**2 * e * (1.0 - e) / kappa + theta * xi**2 * (1.0 - e) ** 2 / (2.0 * kappa)
    return mean, var


def cir_moments_ncx2(v, kappa, theta, xi, h):
    """The same two moments from the scaled noncentral chi-square law (independent route)."""
    e = math.exp(-kappa * h)
    c = xi**2 * (1.0 - e) / (4.0 * kappa)
    df = 4.0 * kappa * theta / xi**2
    nc = v * e / c
    m, s2 = ncx2.stats(df, nc, moments="mv")
    return float(c * m), float(c * c * s2)


def full_truncation_euler_reference(S, K, T, r, q, right, kappa, theta, xi, rho, v0,
                                    n_paths, n_steps, seed):
    """Discounted payoff mean and SE of full-truncation Euler (independent loop)."""
    rng = np.random.default_rng(seed)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    h = T / n_steps
    x = np.full(n_paths, math.log(S))
    v = np.full(n_paths, v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        vp = np.clip(v, 0.0, None)
        zv = rho * z1 + math.sqrt(1.0 - rho * rho) * z2
        x = x + (r - q - vp / 2.0) * h + np.sqrt(vp * h) * z1
        v = v + kappa * (theta - vp) * h + xi * np.sqrt(vp * h) * zv
    w = 1.0 if right == "call" else -1.0
    pay = math.exp(-r * T) * np.maximum(w * (np.exp(x)[:, None] - K[None, :]), 0.0)
    return pay.mean(axis=0), pay.std(axis=0, ddof=1) / math.sqrt(n_paths)


def qe_exp_moment(c, *, a=None, b2=None, p=None, beta=None):
    """E[exp(c v')] by quadrature for one QE branch law (quadratic if ``a`` is given, else exponential)."""
    if a is not None:
        b = math.sqrt(b2)
        f = lambda z: math.exp(c * a * (b + z) ** 2 - 0.5 * z * z) / math.sqrt(2.0 * math.pi)  # noqa: E731
        return integrate.quad(f, -40.0 - b, 40.0, limit=500, epsabs=0.0, epsrel=1e-12)[0]
    tail = integrate.quad(lambda w: beta * math.exp((c - beta) * w), 0.0, math.inf,
                          limit=500, epsabs=0.0, epsrel=1e-12)[0]
    return p + (1.0 - p) * tail
