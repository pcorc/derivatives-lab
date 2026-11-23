"""Independent Heston test oracle: Lewis (2001) single-integral call price on a shifted contour.

This module is a TEST ORACLE. It deliberately does not import ``dlab.models.heston``: the
characteristic function, the pricing formula, the contour and the integrator are all written
separately, so agreement with the library pricer (Gil-Pelaez P1/P2 on composite Gauss-Legendre
panels) is evidence, not a tautology (ERRATA HP-01, HP-16).

Formula (Lewis 2001; Lee 2004; Gatheral 2006, eq. 2.10 is the alpha = 1/2 case), in discounted
form. Let x = ln(S_T / F) with F = S e^{(r-q) tau}, so E[e^x] = 1, and let phi(z) = E[e^{i z x}]
be its characteristic function. With k = ln(F / K) = ln(S / K) + (r - q) tau and a contour
Im z = -alpha, 0 < alpha < 1,

    C = S e^{-q tau} [ 1 - (e^{-(1-alpha) k} / pi)
            * Int_0^inf Re[ e^{i u k} phi(u - i alpha) / ((u - i alpha)(u - i alpha + i)) ] du ].

At alpha = 1/2 the denominator is u^2 + 1/4 and the prefactor S e^{-q tau} e^{-k/2} equals
sqrt(S K) e^{-(r+q) tau / 2}, the textbook form.

Derivation (re-derived for this oracle; needs only moments E[e^{theta x}], 0 <= theta <= 1, which
exist for every Heston parameter set because S is a martingale). Per unit forward the
undiscounted call is c = E[(e^x - e^{-k})^+] = 1 - E[m(x)] with m(x) = min(e^x, e^{-k}). On the
strip 0 < Im z < 1 the transform of m exists:
m^(z) = Int e^{i z x} m(x) dx = e^{-(iz+1)k}/(iz+1) - e^{-(iz+1)k}/(iz) = e^{-(iz+1)k}/(z^2 - iz).
Parseval on the line z = u + i alpha gives E[m(x)] = (1/2pi) Int m^(z) phi(-z) dz. There
z^2 - iz = (u + i alpha)(u + i alpha - i) and e^{-(iz+1)k} = e^{-(1-alpha)k} e^{-iuk}; with
phi(-u - i alpha) = conj(phi(u - i alpha)) the integrand at -u is the conjugate of the one at u,
so folding onto (0, inf) keeps twice the real part of the conjugate, which is the line above.
The tests also check it numerically: the lognormal CF phi(z) = exp(-sigma^2 tau (z^2 + i z) / 2)
must return Black-Scholes for several alpha.

Heston CF of x (Gatheral 2006, ch. 2, "little Heston trap" form; Albrecher et al. 2007):

    a_z   = -z^2/2 - i z/2,   beta = kappa - rho xi i z,   gamma = xi^2 / 2
    d     = sqrt(beta^2 - 4 a_z gamma)
    r_-   = (beta - d) / xi^2,     g = (beta - d) / (beta + d)
    D     = r_- (1 - e^{-d tau}) / (1 - g e^{-d tau})
    C     = kappa [ r_- tau - (2 / xi^2) ln((1 - g e^{-d tau}) / (1 - g)) ]
    phi   = exp(C theta + D v0)

Contour choice. On Im z = -alpha the measure tilted by e^{alpha x} has variance mean reversion
kappa - rho xi alpha; the oracle requires it to be > 0 (Lord and Kahl 2010: no moment explosion
on the contour, smooth integrand near u = 0). ``alpha=None`` picks 1/2 when
kappa - rho xi / 2 > 0 (the textbook contour) and otherwise alpha = kappa / (2 rho xi), half way
to the boundary; this reaches the kappa - rho xi < 0 regime (ERRATA HP-18) at any maturity. An
explicit alpha outside (0, 1) or with kappa - rho xi alpha <= 0 raises ValueError. As a guard
against a principal-log branch crossing (the "Heston trap"), the oracle scans the argument of the
log on a dense u grid and raises if it jumps by more than pi between neighbours.

Integration: scipy.integrate.quad over [0, U], split into a geometric head and uniform pieces
holding a few oscillations of e^{iuk} each; U is the first point of a doubling ladder where the
integrand modulus |phi(U - i alpha)| / |(U - i alpha)(U - i alpha + i)| <= 1e-18. quad's
roundoff warning (raised on pieces whose integral is below the 1e-15 absolute floor) is
silenced; instead the summed quad error estimate must stay below 1e-11 per unit of the integral,
or the oracle raises RuntimeError.

Sources: Lewis (2001) "A simple option formula for general jump-diffusion and other exponential
Levy processes"; Lee (2004) "Option pricing by transform methods: extensions, unification and
error control"; Gatheral (2006) "The Volatility Surface", ch. 2; Lord and Kahl (2010) on
complex-log continuity; ERRATA HP-01, HP-16, HP-18.

Limitations: calls only (puts by parity in the caller); xi > 0 only (no xi -> 0 limit branch; the
(beta - d)/xi^2 form cancels for xi below ~1e-3); accuracy is set by quad's tolerances (about
1e-13 absolute on the integral, so about 1e-13 * S e^{-q tau} e^{-(1-alpha)k} on the price;
per-piece absolute tolerance floored at 1e-15, so very oscillatory cases with thousands of pieces
are good to ~1e-12 of that scale), and it is slow (a Python loop over strikes with scalar complex
arithmetic). Fine for a test oracle; not meant for production.
"""
from __future__ import annotations

import cmath
import math
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

__all__ = ["heston_cf_logfwd", "bs_cf_logfwd", "lewis_call_from_cf", "heston_call_lewis",
           "heston_lewis_alpha"]

_MAX_QUAD_ERR = 1e-11   # summed quad error estimate allowed per unit of the integral


def heston_cf_logfwd(z: complex, tau, kappa, theta, xi, rho, v0) -> complex:
    """Heston CF of x = ln(S_T/F) at a complex scalar z (Gatheral little-trap form)."""
    z = complex(z)
    a_z = -0.5 * z * z - 0.5j * z
    beta = kappa - rho * xi * 1j * z
    gamma = 0.5 * xi * xi
    d = cmath.sqrt(beta * beta - 4.0 * a_z * gamma)
    r_minus = (beta - d) / (xi * xi)
    g = (beta - d) / (beta + d)
    edt = cmath.exp(-d * tau)
    D = r_minus * (1.0 - edt) / (1.0 - g * edt)
    C = kappa * (r_minus * tau - (2.0 / (xi * xi)) * cmath.log((1.0 - g * edt) / (1.0 - g)))
    return cmath.exp(C * theta + D * v0)


def _log_argument_phase(u: np.ndarray, alpha, tau, kappa, xi, rho) -> np.ndarray:
    """Principal arg of (1 - g e^{-d tau}) / (1 - g) on z = u - i alpha (vectorised, same CF)."""
    z = u - 1j * alpha
    beta = kappa - rho * xi * 1j * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    g = (beta - d) / (beta + d)
    edt = np.exp(-d * tau)
    return np.angle((1.0 - g * edt) / (1.0 - g))


def bs_cf_logfwd(z: complex, sigma, tau) -> complex:
    """Lognormal CF of x = ln(S_T/F): x ~ N(-sigma^2 tau / 2, sigma^2 tau)."""
    z = complex(z)
    return cmath.exp(-0.5 * sigma * sigma * tau * (z * z + 1j * z))


def _weight(u: float, alpha: float) -> complex:
    zc = complex(u, -alpha)
    return 1.0 / (zc * (zc + 1j))


def _upper_limit(cf, alpha: float, start: float = 8.0, tol: float = 1e-18) -> float:
    """First U on a doubling ladder with |phi(U - i alpha) / ((U - i alpha)(U - i alpha + i))|
    <= tol."""
    U = start
    for _ in range(80):
        if abs(cf(complex(U, -alpha)) * _weight(U, alpha)) <= tol:
            return U
        U *= 2.0
    raise RuntimeError("Lewis oracle: CF does not decay")


def lewis_call_from_cf(cf, S, K, tau, r, q=0.0, *, alpha=0.5, epsabs=1e-13, epsrel=1e-12):
    """Call price(s) from a CF of x = ln(S_T/F) by the Lewis single integral on Im z = -alpha.

    ``cf`` maps a complex scalar z to E[e^{i z x}]; it must be analytic on the strip
    -1 <= Im z <= 0. Loops over strikes.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("Lewis contour Im z = -alpha needs 0 < alpha < 1")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    F = S * math.exp((r - q) * tau)
    U = _upper_limit(cf, alpha)
    out = np.empty(K.size)
    for j, Kj in enumerate(K):
        k = math.log(F / Kj)
        n_unif = max(8, int(math.ceil(U * (abs(k) + 1.0) / (8.0 * math.pi))))
        n_unif = min(n_unif, 20000)
        head_top = min(1.0, U / 8.0)
        edges = np.unique(np.concatenate((
            [0.0], np.geomspace(head_top * 1e-4, head_top, 9),
            np.linspace(head_top, U, n_unif + 1))))
        n_pieces = edges.size - 1

        def f(u, k=k):
            return (cmath.exp(1j * u * k) * cf(complex(u, -alpha)) * _weight(u, alpha)).real

        piece_abs = max(epsabs / n_pieces, 1e-15)  # below ~1e-15 quad only reports roundoff
        total = 0.0
        total_err = 0.0
        with warnings.catch_warnings():
            # quad's roundoff heuristic fires on pieces whose integral is below the absolute
            # floor; its own error estimate is checked below instead.
            warnings.simplefilter("ignore", IntegrationWarning)
            for a, b in zip(edges[:-1], edges[1:]):
                val, err = quad(f, a, b, epsabs=piece_abs, epsrel=epsrel, limit=200)
                total += val
                total_err += err
        if not total_err <= _MAX_QUAD_ERR * max(1.0, abs(total)):
            raise RuntimeError(f"Lewis oracle: quad error estimate {total_err:.3g} too large")
        out[j] = S * math.exp(-q * tau) * (1.0 - math.exp(-(1.0 - alpha) * k) * total / math.pi)
    return out


def heston_lewis_alpha(kappa, xi, rho) -> float:
    """Default contour: 1/2 when kappa - rho xi / 2 > 0, else kappa / (2 rho xi)."""
    if kappa - 0.5 * rho * xi > 0.0:
        return 0.5
    return 0.5 * kappa / (rho * xi)


def heston_call_lewis(S, K, tau, r, q, kappa, theta, xi, rho, v0, *, alpha=None, **quad_kw):
    """Heston European call(s) by the Lewis formula with the oracle's own CF.

    ``alpha=None`` chooses the contour by ``heston_lewis_alpha``; an explicit alpha must satisfy
    0 < alpha < 1 and kappa - rho xi alpha > 0.
    """
    if not (xi > 0.0 and kappa > 0.0 and theta > 0.0 and v0 > 0.0 and -1.0 < rho < 1.0):
        raise ValueError("oracle needs kappa, theta, xi, v0 > 0 and -1 < rho < 1")
    if alpha is None:
        alpha = heston_lewis_alpha(kappa, xi, rho)
    if not 0.0 < alpha < 1.0:
        raise ValueError("Lewis contour Im z = -alpha needs 0 < alpha < 1")
    if not kappa - rho * xi * alpha > 0.0:
        raise ValueError("Lewis contour Im z = -alpha needs kappa - rho*xi*alpha > 0")

    def cf(z):
        return heston_cf_logfwd(z, tau, kappa, theta, xi, rho, v0)

    U = _upper_limit(cf, alpha)
    grid = np.concatenate(([0.0], np.geomspace(1e-8, U, 20000)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        jumps = np.abs(np.diff(_log_argument_phase(grid, alpha, tau, kappa, xi, rho)))
    if np.any(jumps > math.pi):
        raise RuntimeError("Lewis oracle: principal-log branch crossing on the contour")
    return lewis_call_from_cf(cf, S, K, tau, r, q, alpha=alpha, **quad_kw)
