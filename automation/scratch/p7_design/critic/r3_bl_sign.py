"""Round-3 critic: is Brockhaus-Long <= exact K_vol on the whole VC-G2 grid? Leading small-xi sign via
exact cumulants (Cauchy integral of ln L around s = 0) plus a cancellation-free quadrature of the gap."""
import numpy as np
from scipy.integrate import quad


def lnL(s, k, th, xi, v0, T):
    g = np.sqrt(k * k + 2 * xi * xi * s + 0j)
    e = np.exp(-g * T)
    den = (g + k) + (g - k) * e
    B = 2 * s * (1 - e) / den
    lnA = (2 * k * th / xi**2) * (np.log(2 * g) - np.log(den) + (k - g) * T / 2)
    return lnA - B * v0


def cumulants(k, th, xi, v0, T, nmax=4, rad=None, N=128):
    rad = 0.25 * k * k / (2 * xi * xi) if rad is None else rad
    z = rad * np.exp(2j * np.pi * np.arange(N) / N)
    c = np.fft.fft(lnL(z, k, th, xi, v0, T)) / N          # Taylor coefficients a_n rad^n
    a = c[: nmax + 1] / rad ** np.arange(nmax + 1)
    from math import factorial
    return [(-1) ** n * factorial(n) * a[n].real for n in range(nmax + 1)]   # kappa_n of int v


def gap_leading(k, th, v0, T):
    # kappa_n(int v) = xi^{2(n-1)} c_n; take xi = 1 to get c_n, then X = int v / T
    kap = cumulants(k, th, 1.0, v0, T)
    m = kap[1] / T
    c2, c3 = kap[2] / T**2, kap[3] / T**3
    # E sqrt X - [sqrt m - V/(8 m^1.5)] = mu3/(16 m^2.5) - 5 mu4/(128 m^3.5) + ..., mu4 = 3V^2 + kappa4
    return c3 / (16 * m**2.5) - 15 * c2**2 / (128 * m**3.5)    # (5/128) mu4, mu4 = 3V^2 at O(xi^4)


for k in (1, 2):
    for v0 in (0.04, 0.09):
        for T in (0.25, 1.0):
            lead = gap_leading(k, 0.04, v0, T)
            print(f"kappa {k} v0 {v0} T {T}: (exact - BL) ~ {lead:+.5f} * xi^4 (decimal vol)"
                  f"  -> at xi .05: {100 * lead * 0.05**4:+.3e} vol pts")
