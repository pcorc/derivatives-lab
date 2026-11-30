"""R3-HMC-03: the carried units text of ``rho_b`` (HP-28) must state what the number is (ERRATA GV-02):
dV/dr with the carry b = r - q held fixed (r and q shifted together), = -tau V. It must not call it a
derivative with respect to b, which contradicts "b fixed" and invites summing it with rho or epsilon."""
from __future__ import annotations

import re

import numpy as np

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close

P = HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)


def _check_text(txt):
    assert "dV/dr" in txt, txt
    assert not re.search(r"dV\s*/\s*db", txt), txt
    assert re.search(r"b = r - q\b.*\bfixed|fixed.*\bb = r - q", txt), txt
    assert "-tau V" in txt and "GV-02" in txt, txt


def test_grid_rho_b_units_text():
    res = heston.price_grid(100.0, 100.0, 1.0, 0.03, 0.0, "call", params=P, greeks=True)
    _check_text(res.diagnostics["sensitivity_units"]["rho_b"])
    # the value is the b-fixed rho: -tau V (GV-02, analytic: V = e^{-r tau} E[payoff] at fixed forward)
    assert_close(res.greeks.extras["rho_b"], -1.0 * res.price, rtol=1e-15)


def test_vega_report_rho_b_units_text():
    rep = heston.vega_report(100.0, np.array([90.0, 110.0]), 0.5, 0.03, 0.01, "call", params=P)
    _check_text(rep.units["rho_b"])
