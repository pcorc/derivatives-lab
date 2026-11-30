"""Breeden-Litzenberger and the forward PDE for the Bachelier pricer (Phase 8 contract §2.2 BA-G20; BA.C05).

* ``measures.q_density_from_calls`` on a forward-space call strip priced by ``price_forward`` (r = 0, so
  e^{rT} = 1) recovers the terminal density phi(d)/sigma_T (``_p8_oracle.bachelier.density_forward``):
  rtol 1e-6 for |d| <= 3 at strike step 1e-3 sigma_T, elsewhere atol 1e-8/sigma_T (the second difference
  carries a roundoff of about eps 4 sigma_T / dK^2 = 9e-10/sigma_T); trapezoid mass 1 within 1e-10.
* Forward PDE: dC/dT = (sigma_n^2/2) d2C/dK2, i.e. -theta = (sigma_n^2/2) gamma in forward space (closed form),
  checked by finite differences of the prices; the density satisfies dp/dT = (sigma_n^2/2) d2p/dx2 (FD on
  the library's forward gamma, which equals d2C/dK2 = p in forward space, BA-27).
* Spot space (BA-27): Gamma_S / (d2V/dK2) = e^{2(r - q)T} (= 1.030455 at the evidence point S 100, K 102,
  T .5, r .05, q .02, sigma_n 12), with d2V/dK2 by finite differences of the spot prices.

Sources: SPEC_bachelier_1900 §3.5; catalog BA.C05; ERRATA BA-27; contract §2.2 BA-G20, §0.4 BA-27.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.measures import q_density_from_calls
from dlab.models import bachelier
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O


@pytest.mark.parametrize("F, T, sn", [(100.0, 1.0, 20.0), (-0.5, 1.0, 0.8), (0.02, 0.25, 0.01)])
def test_breeden_litzenberger_recovers_the_normal_density(F, T, sn):
    sT = sn * math.sqrt(T)
    dK = 1e-3 * sT
    n = int(round(16.0 * sT / dK))
    K = F - 8.0 * sT + dK * np.arange(n + 1)
    C = bachelier.price_forward(F, K, T, sn, "call").price
    out = q_density_from_calls(K, C, T, 0.0)
    Ki, dens = out["strikes"], out["density"]
    ref = O.density_forward(Ki, F, T, sn)
    d = (F - Ki) / sT
    inner = np.abs(d) <= 3.0
    assert_close(dens[inner], ref[inner], rtol=1e-6, label="B-L |d| <= 3")
    assert_close(dens[~inner], ref[~inner], atol=1e-8 / sT, label="B-L tails")
    assert abs(out["mass"] - 1.0) <= 1e-10, out["mass"]
    assert_close(out["mean"], F, atol=1e-8 * max(1.0, abs(F), sT), label="mean = forward")


@pytest.mark.parametrize("F, K, T, sn", [(100.0, 95.0, 1.0, 20.0), (0.3, 0.1, 2.0, 0.5), (-0.5, -1.0, 0.5, 0.8)])
def test_forward_pde_on_prices(F, K, T, sn):
    g = bachelier.price_forward(F, K, T, sn, "call", greeks=True).greeks
    gc = O.greeks_forward(F, K, T, sn, "call")
    # closed form: theta = dV/dt = -dC/dT = -(sigma_n^2/2) gamma
    assert_close(-g.theta, 0.5 * sn * sn * g.gamma, rtol=1e-12, label="-theta = sigma^2/2 gamma")
    assert_close(-gc["theta"], 0.5 * sn * sn * gc["gamma"], rtol=1e-12, label="oracle identity")
    sT = sn * math.sqrt(T)
    hT, hK = 1e-4 * T, 1e-3 * sT

    def c(KK, TT):
        return bachelier.price_forward(F, KK, TT, sn, "call").price

    dCdT = (c(K, T + hT) - c(K, T - hT)) / (2.0 * hT)
    d2CdK2 = (c(K + hK, T) - 2.0 * c(K, T) + c(K - hK, T)) / (hK * hK)
    assert_close(dCdT, 0.5 * sn * sn * d2CdK2, rtol=1e-6, label="FD forward PDE")
    assert_close(d2CdK2, g.gamma, rtol=1e-6, label="d2C/dK2 = gamma (forward space)")


@pytest.mark.parametrize("x", [-2.0, -0.5, 0.0, 0.7, 2.5])
def test_density_heat_equation(x):
    """p(x, T) = forward gamma at strike x: dp/dT = (sigma_n^2/2) d2p/dx2 (FD in T and in x)."""
    F, T, sn = 0.0, 1.0, 1.0

    def p(xx, TT):
        return bachelier.price_forward(F, xx, TT, sn, "call", greeks=True).greeks.gamma

    assert_close(p(x, T), O.density_forward(x, F, T, sn), rtol=1e-13, label="gamma = density")
    hT, hx = 1e-4, 1e-3
    dpdT = (p(x, T + hT) - p(x, T - hT)) / (2.0 * hT)
    d2p = (p(x + hx, T) - 2.0 * p(x, T) + p(x - hx, T)) / (hx * hx)
    assert_close(dpdT, 0.5 * sn * sn * d2p, rtol=1e-6, atol=1e-9, label="heat equation")


def test_spot_space_gamma_to_strike_curvature_ratio_ba27():
    S, K, T, r, q, sn = 100.0, 102.0, 0.5, 0.05, 0.02, 12.0
    ratio = O.spot_strike_gamma_ratio(r, q, T)
    assert_close(ratio, 1.030455, rtol=5e-7, label="printed ratio")
    gamma = bachelier.price(S, K, T, r, sn, q, "call", greeks=True).greeks.gamma
    hK = 1e-3 * sn * math.sqrt(T)

    def v(KK):
        return bachelier.price(S, KK, T, r, sn, q, "call").price

    d2VdK2 = (v(K + hK) - 2.0 * v(K) + v(K - hK)) / (hK * hK)
    assert_close(gamma / d2VdK2, ratio, rtol=1e-6, label="Gamma_S / d2V/dK2")
    assert abs(gamma / d2VdK2 - 1.0) > 1e-2            # not 1 in spot space (BA-27)
