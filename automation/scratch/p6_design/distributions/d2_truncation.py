"""Truncated standardized Student-t: the two readings of 'truncated at +-10 sd' (numpy/scipy only).

A ('pre'):  truncate the unit-variance t at +-c, rescale -> final support +-c*k(c) (> c).
B ('final'): choose the pre-truncation point a so the FINAL unit-variance law has support exactly
             +-c: a / sqrt(v(a)) = c, v(a) = Var(W | |W| <= a), W unit-variance t.
Closed form for nu = 4 (derived; checked here): v(a) = a^2 / (a^2 + 3), so B gives a = sqrt(c^2 - 3).
"""
import math
import numpy as np
from scipy import integrate, optimize, stats


def quad(f, a, b):
    return integrate.quad(f, a, b, limit=500, epsabs=1e-16, epsrel=1e-14)[0]


def unit_t(nu):
    sc = math.sqrt((nu - 2) / nu)
    return (lambda w: stats.t.pdf(w / sc, nu) / sc), sc


def v_trunc(nu, a):
    pdf, sc = unit_t(nu)
    mass = 1 - 2 * stats.t.cdf(-a / sc, nu)
    return 2 * quad(lambda w: w * w * pdf(w), 0, a) / mass, mass


print("nu=4 closed form check v(a) = a^2/(a^2+3):")
for a in (2.0, 5.0, 9.848857801796104, 10.0, 20.0):
    v, mass = v_trunc(4.0, a)
    A = a * math.sqrt(2)  # raw t4 units
    mass_cf = A * (A * A + 6) / (A * A + 4) ** 1.5
    print(f"  a={a}: v quad={v:.16f} closed={a*a/(a*a+3):.16f} diff={v - a*a/(a*a+3):.2e};"
          f" mass quad={mass:.16f} closed={mass_cf:.16f}")

print()
print("Reading B: solve a/sqrt(v(a)) = c")
for nu in (2.05, 2.5, 3.0, 4.0, 5.0, 8.0):
    for c in (5.0, 10.0):
        g = lambda a: a / math.sqrt(v_trunc(nu, a)[0]) - c
        a = optimize.brentq(g, 1e-3 + math.sqrt(3) * 0 + 0.5, c, xtol=1e-15, rtol=1e-15)
        v, mass = v_trunc(nu, a)
        pdf, sc = unit_t(nu)
        k = 1 / math.sqrt(v)
        # kurtosis of the final law
        m4 = 2 * quad(lambda w: w**4 * pdf(w), 0, a) / mass * k**4
        eabs = 2 * quad(lambda w: w * pdf(w), 0, a) / mass * k
        print(f"  nu={nu} c={c}: a_pre={a:.15f} (raw-t units {a/sc:.12f}) tail_mass_cut={1-mass:.6e}"
              f" var_pre={v:.15f} rescale={k:.15f} exkurt={m4-3:.10f} E|z|={eabs:.15f}")
print("  nu=4 closed a = sqrt(c^2-3):", math.sqrt(97.0), math.sqrt(22.0))
