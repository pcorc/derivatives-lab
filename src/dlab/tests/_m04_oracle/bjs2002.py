"""Independent oracle: Bjerksund & Stensland (2002) two-step-boundary American approximation.

A plain transcription of the formulas as printed in Haug (2007), "The Complete Guide to Option
Pricing Formulas", 2nd ed., §3.2.2 (call in Haug's generalized notation with cost of carry b; puts
through the put-call transformation P(S, K, T, r, b, sigma) = C(K, S, T, r - b, -b, sigma)). It
is written separately from ``dlab.models.approximations`` and shares no code with it:

* direct powers and products (no log-space evaluation), valid on moderate parameter grids only;
* the bivariate normal CDF by Owen's T function (``scipy.special.owens_t``), whereas the library
  integrates the conditional density in log space;
* no exact-European gates, band-regime refusal or degenerate-trigger fallbacks, so callers must
  stay in the regime 0 < q, sigma well above 0, and S below the first trigger.

``psi_quadrature`` evaluates the two-period expectation behind psi by a one-dimensional quadrature
over ln S(t1) with the killed transition densities (the method of images), a third route that does
not use the bivariate normal at all; it checks the psi transcription itself (e.g. the signs of e3,
e4 and the correlation -rho of the second-period reflection terms).
"""
from __future__ import annotations

import math

from scipy.integrate import quad
from scipy.special import ndtr, owens_t

T1_FRACTION = 0.5 * (math.sqrt(5.0) - 1.0)


def bvn(h, k, rho):
    """P(X <= h, Y <= k) for standard normals with correlation rho (Owen 1956, T function)."""
    s = math.sqrt(1.0 - rho * rho)
    if h == 0.0 and k == 0.0:
        return 0.25 + math.asin(rho) / (2.0 * math.pi)
    if h == 0.0:
        h = 1e-300
    if k == 0.0:
        k = 1e-300
    a_h = (k - rho * h) / (h * s)
    a_k = (h - rho * k) / (k * s)
    corr = 0.0 if h * k > 0.0 else 0.5
    return 0.5 * ndtr(h) + 0.5 * ndtr(k) - owens_t(h, a_h) - owens_t(k, a_k) - corr


def phi(S, T, gamma, H, I, r, b, sigma):
    """Haug's phi(S, T, gamma, H, I)."""
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1.0) * sigma**2
    kappa = 2.0 * b / sigma**2 + (2.0 * gamma - 1.0)
    v = sigma * math.sqrt(T)
    d1 = -(math.log(S / H) + (b + (gamma - 0.5) * sigma**2) * T) / v
    d2 = -(math.log(I**2 / (S * H)) + (b + (gamma - 0.5) * sigma**2) * T) / v
    return math.exp(lam * T) * S**gamma * (ndtr(d1) - (I / S)**kappa * ndtr(d2))


def psi(S, T, gamma, H, I2, I1, t1, r, b, sigma):
    """Haug's psi(S, T, gamma, H, I2, I1, t1)."""
    mu = b + (gamma - 0.5) * sigma**2
    v1, v = sigma * math.sqrt(t1), sigma * math.sqrt(T)
    e1 = (math.log(S / I1) + mu * t1) / v1
    e2 = (math.log(I2**2 / (S * I1)) + mu * t1) / v1
    e3 = (math.log(S / I1) - mu * t1) / v1
    e4 = (math.log(I2**2 / (S * I1)) - mu * t1) / v1
    f1 = (math.log(S / H) + mu * T) / v
    f2 = (math.log(I2**2 / (S * H)) + mu * T) / v
    f3 = (math.log(I1**2 / (S * H)) + mu * T) / v
    f4 = (math.log(S * I1**2 / (H * I2**2)) + mu * T) / v
    rho = math.sqrt(t1 / T)
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1.0) * sigma**2
    kappa = 2.0 * b / sigma**2 + (2.0 * gamma - 1.0)
    return math.exp(lam * T) * S**gamma * (
        bvn(-e1, -f1, rho)
        - (I2 / S)**kappa * bvn(-e2, -f2, rho)
        - (I1 / S)**kappa * bvn(-e3, -f3, -rho)
        + (I1 / I2)**kappa * bvn(-e4, -f4, -rho))


def psi_quadrature(S, T, gamma, H, I2, I1, t1, r, b, sigma):
    """e^{-rT} E[S_T^gamma 1{S_T <= H, max_[0,t1] S < I2, max_[t1,T] S < I1}] by quadrature over
    x = ln S(t1) (H <= I1 <= I2, S < I2). Under the gamma-tilted measure ln S has drift
    mu = b + (gamma - 1/2) sigma^2 and the prefactor is e^{lambda T} S^gamma."""
    mu = b + (gamma - 0.5) * sigma**2
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1.0) * sigma**2
    x0, u, l1, h = math.log(S), math.log(I2), math.log(I1), math.log(min(H, I1))
    v1, tau = sigma * math.sqrt(t1), T - t1
    v2 = sigma * math.sqrt(tau)

    def npdf(z):
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    def killed_density(x):      # first period, killed at u (method of images)
        return (npdf((x - x0 - mu * t1) / v1)
                - math.exp(2.0 * mu * (u - x0) / sigma**2)
                * npdf((x - 2.0 * u + x0 - mu * t1) / v1)) / v1

    def second(x):              # P(X_T <= h, no hit of l1 on [t1, T] | X_t1 = x), x < l1
        return (ndtr((h - x - mu * tau) / v2)
                - math.exp(2.0 * mu * (l1 - x) / sigma**2)
                * ndtr((h - 2.0 * l1 + x - mu * tau) / v2))

    lo = x0 + mu * t1 - 14.0 * v1
    val, _ = quad(lambda x: killed_density(x) * second(x), lo, l1, epsabs=1e-14, epsrel=1e-12,
                  limit=400)
    return math.exp(lam * T) * S**gamma * val


def triggers(K, T, r, b, sigma):
    """(beta, I1, I2, t1) as in Haug: I1 from h(t1), I2 from h(T)."""
    t1 = T1_FRACTION * T
    beta = (0.5 - b / sigma**2) + math.sqrt((b / sigma**2 - 0.5)**2 + 2.0 * r / sigma**2)
    b_inf = beta / (beta - 1.0) * K
    b0 = max(K, r / (r - b) * K)
    h1 = -(b * t1 + 2.0 * sigma * math.sqrt(t1)) * K**2 / ((b_inf - b0) * b0)
    h2 = -(b * T + 2.0 * sigma * math.sqrt(T)) * K**2 / ((b_inf - b0) * b0)
    I1 = b0 + (b_inf - b0) * (1.0 - math.exp(h1))
    I2 = b0 + (b_inf - b0) * (1.0 - math.exp(h2))
    return beta, I1, I2, t1


def call_with_triggers(S, K, T, r, b, sigma, beta, I1, I2, t1):
    """Value of the two-step trigger strategy (I2 on [0, t1], I1 on [t1, T]); S < I2."""
    a1 = (I1 - K) * I1**(-beta)
    a2 = (I2 - K) * I2**(-beta)
    p = dict(r=r, b=b, sigma=sigma)
    return (a2 * S**beta - a2 * phi(S, t1, beta, I2, I2, **p)
            + phi(S, t1, 1.0, I2, I2, **p) - phi(S, t1, 1.0, I1, I2, **p)
            - K * phi(S, t1, 0.0, I2, I2, **p) + K * phi(S, t1, 0.0, I1, I2, **p)
            + a1 * phi(S, t1, beta, I1, I2, **p) - a1 * psi(S, T, beta, I1, I2, I1, t1, **p)
            + psi(S, T, 1.0, I1, I2, I1, t1, **p) - psi(S, T, 1.0, K, I2, I1, t1, **p)
            - K * psi(S, T, 0.0, I1, I2, I1, t1, **p) + K * psi(S, T, 0.0, K, I2, I1, t1, **p))


def call(S, K, T, r, b, sigma):
    """Bjerksund-Stensland (2002) American call (generalized carry b); returns (value, I1, I2)."""
    beta, I1, I2, t1 = triggers(K, T, r, b, sigma)
    if S >= I2:
        return S - K, I1, I2
    return call_with_triggers(S, K, T, r, b, sigma, beta, I1, I2, t1), I1, I2


def put(S, K, T, r, b, sigma):
    """P(S, K, T, r, b, sigma) = C(K, S, T, r - b, -b, sigma)."""
    return call(K, S, T, r - b, -b, sigma)[0]
