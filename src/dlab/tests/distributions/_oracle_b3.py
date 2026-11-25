"""B3's own reference helpers for the ``dlab.distributions`` tests (numpy / scipy / stdlib only).

Purpose
    Independent references the shared ``dlab.tests._p6_oracle.distributions`` module does not provide
    (task-brief override of contract §1.4: a builder writes its own ``_oracle_<builder>.py`` instead of a
    proposal merge). This module never imports ``dlab`` (asserted by an AST scan in
    ``test_laws_protocol.py``):

    * ``ibeta_series(a, b, x)``: the regularized incomplete beta function by its hypergeometric series,
      summed with ``math.fsum`` in log space. A route independent of ``scipy.special.betainc``, used to
      check the Student-t tail probabilities far beyond the reach of quadrature (down to 1e-300).
    * ``t_lower_tail(nu, t)``: P(T_ν ≤ −|t|) of the raw Student t by that series (x = ν/(ν + t²) ≤ 0.9).
    * ``LawDensity``: an adapter that exposes a library law's density through the scalar interface the
      oracle quadrature (``_p6_oracle.distributions.moment_quad`` / ``quad_line``) expects (``logpdf``,
      ``support``, ``kinks``), so the library density is integrated by the oracle's own machinery.

Equations
    I_x(a, b) = x^a (1 − x)^b / (a·B(a, b)) · Σ_{k≥0} (a + b)_k / (a + 1)_k · x^k  (A&S 26.5.4 / DLMF 8.17.8);
    P(T_ν ≤ −t) = ½·I_{ν/(ν+t²)}(ν/2, ½)  (t ≥ 0).

Limitations
    The series converges geometrically at rate x; it is restricted to x ≤ 0.9 (≤ about 400 terms) and
    raises ValueError outside it. ln B(a, b) comes from ``scipy.special.betaln`` (a different routine from
    ``betainc``), accurate to about 1e-15 relative at the parameters used here.

Sources: Phase 6 interface contract §1.4, §4.4, §13.4 (golden values only from independent
implementations); task-brief oracle-addition override; Abramowitz & Stegun 26.5.4, 26.7.1.
"""
from __future__ import annotations

import math
from typing import Any

from scipy import special

__all__ = ["ibeta_series", "t_lower_tail", "LawDensity"]

#: largest series argument accepted (rate of geometric convergence)
SERIES_X_MAX = 0.9


def ibeta_series(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) by the hypergeometric series, 0 < x ≤ 0.9."""
    if not (0.0 < x <= SERIES_X_MAX):
        raise ValueError(f"ibeta_series needs 0 < x <= {SERIES_X_MAX}, got {x!r}")
    terms = [1.0]
    term = 1.0
    k = 0
    while True:
        term *= (a + b + k) / (a + 1.0 + k) * x
        k += 1
        terms.append(term)
        if term < 1e-18 * terms[0] and term < 1e-18 * math.fsum(terms):
            break
        if k > 200_000:                                   # pragma: no cover - guard
            raise RuntimeError("ibeta_series did not converge")
    log_pre = a * math.log(x) + b * math.log1p(-x) - math.log(a) - float(special.betaln(a, b))
    return math.exp(log_pre + math.log(math.fsum(terms)))


def t_lower_tail(nu: float, t: float) -> float:
    """P(T_ν ≤ −|t|) for the raw (unscaled) Student t, by ``ibeta_series`` (needs ν/(ν + t²) ≤ 0.9)."""
    x = nu / (nu + t * t)
    return 0.5 * ibeta_series(0.5 * nu, 0.5, x)


class LawDensity:
    """A library law's density in the oracle quadrature's scalar interface.

    ``logpdf(z)`` returns ``float(law.logpdf(z))``; ``support`` and ``kinks`` are copied (no kinks for the
    smooth laws). The quadrature itself (panels, QAGI, error checks) is the oracle's."""

    def __init__(self, law: Any, kinks: tuple[float, ...] = ()):
        self.law = law
        self.name = str(law.name)
        self.support = (float(law.support[0]), float(law.support[1]))
        self.kinks = tuple(float(k) for k in kinks)

    def logpdf(self, z: float) -> float:
        return float(self.law.logpdf(z))

    def pdf(self, z: float) -> float:
        return float(self.law.pdf(z))
