"""HE7 / HE-G7: Forde-Jacquier long-maturity ATM vol (ERRATA MS-02; contract §0.3 HE7, §4.2).

sigma_inf^2 = 4 kappa theta / (a + sqrt(a^2 + xi^2 (1 - rho^2))), a = 2 kappa - rho xi, against the oracle's
closed form and its -8 min Lambda(p) (rtol 1e-9). Forward-ATM implied vols from ``price_grid`` +
``vol.implied_vol`` at T 1 ... 120 against the oracle's adaptive-quad Lewis IVs; the approach to sigma_inf
(|IV(60) - sigma_inf| < 1e-3 while |IV(60) - sqrt(theta)| > 5e-3), the log-log slope over T 30 ... 120 in
[-1.1, -0.85] and the quadratic-in-1/T extrapolation of IV^2 (within 1e-5 / 1e-4 of sigma_inf). The limit
never equals sqrt(theta) for xi > 0, does not depend on v0, and is NaN with a code when kappa - rho xi <= 0.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc
from dlab.vol import implied_vol

SETS = orc.G7_SETS
TS = np.array(orc.G7_T)
G7 = orc.GOLDENS["HE-G7"].values


def _params(name):
    return HestonParams(**dict(zip(orc.PARAM_NAMES, SETS[name])))


def _grid_atm_ivs(p):
    res = heston.price_grid(100.0, 100.0, TS, 0.0, 0.0, params=p)
    assert np.all(res.diagnostics["quad_converged"])
    iv = implied_vol(res.price, 100.0, 100.0, TS, 0.0, 0.0, "call")
    return np.asarray(iv, dtype=float).reshape(TS.size)


@pytest.mark.replication
@pytest.mark.parametrize("name", list(SETS))
def test_sigma_inf_closed_form_and_lambda_minimum(name):
    """Exact replication of sigma_inf (MS-02 corrected value)."""
    k, th, xi, rho, v0 = SETS[name]
    sig = heston.long_maturity_atm_vol(_params(name))
    assert isinstance(sig, float)
    assert_close(sig, orc.fj_sigma_inf(k, th, xi, rho), rtol=1e-12)
    assert_close(sig, orc.fj_sigma_inf_by_min(k, th, xi, rho)[0], rtol=1e-9)
    assert_close(sig, G7[name]["sigma_inf"], rtol=1e-11)


@pytest.mark.crossval
@pytest.mark.parametrize("name", list(SETS))
def test_long_maturity_atm_ivs_match_oracle(name):
    iv = _grid_atm_ivs(_params(name))
    assert_close(iv, G7[name]["atm_iv"], rtol=1e-9, label=name)


@pytest.mark.crossval
def test_approach_to_the_limit_ms02_set():
    p = _params("ms02")
    sig = heston.long_maturity_atm_vol(p)
    iv = _grid_atm_ivs(p)
    i60 = int(np.flatnonzero(TS == 60.0)[0])
    assert abs(iv[i60] - sig) < 1e-3
    assert abs(iv[i60] - math.sqrt(p.theta)) > 5e-3          # MS-02: not sqrt(theta)
    slope = orc.fj_loglog_slope(TS, iv, sig)
    assert -1.1 <= slope <= -0.85, slope
    assert abs(orc.fj_extrapolate(TS, iv) - sig) < 1e-5


@pytest.mark.crossval
def test_feller_violating_set_and_small_xi():
    p = _params("feller_violating")
    sig = heston.long_maturity_atm_vol(p)
    iv = _grid_atm_ivs(p)
    assert abs(orc.fj_extrapolate(TS, iv) - sig) < 1e-4
    assert abs(sig - math.sqrt(p.theta)) > 1e-2
    ps = _params("small_xi")
    s_small = heston.long_maturity_atm_vol(ps)
    assert_close(s_small, G7["small_xi"]["sigma_inf"], rtol=1e-11)
    assert_close(_grid_atm_ivs(ps)[-1], G7["small_xi"]["atm_iv"][-1], rtol=1e-9)


def test_limit_does_not_depend_on_v0_and_is_sqrt_theta_at_xi_zero():
    p = _params("ms02")
    base = heston.long_maturity_atm_vol(p)
    for v0 in (0.01, 0.09, 0.5):
        assert_close(heston.long_maturity_atm_vol(p.replace(v0=v0)), base, rtol=1e-15)
    assert_close(heston.long_maturity_atm_vol(p.replace(xi=0.0)), math.sqrt(p.theta), rtol=1e-15)
    for xi in (0.05, 0.4, 1.0):
        assert heston.long_maturity_atm_vol(p.replace(xi=xi)) < math.sqrt(p.theta)


@pytest.mark.parametrize("kappa, xi, rho", [(0.5, 1.0, 0.9), (0.5, 1.0, 0.5)])
def test_nonpositive_kappa_minus_rho_xi_is_nan_with_code(kappa, xi, rho):
    p = HestonParams(kappa=kappa, theta=0.04, xi=xi, rho=rho, v0=0.04)
    assert p.kappa_minus_rho_xi <= 0.0
    sig, info = heston.long_maturity_atm_vol(p, return_info=True)
    assert math.isnan(sig) and info["code"] == "kappa_minus_rho_xi_nonpositive"
    assert math.isnan(heston.long_maturity_atm_vol(p))


def test_info_and_input_policy():
    sig, info = heston.long_maturity_atm_vol(_params("ms02"), return_info=True)
    assert info["code"] == "ok" and info["measure"] == "Q-model:heston"
    assert_close(info["sigma_inf_sq"], sig * sig, rtol=1e-15)
    with pytest.raises(ValueError, match="params"):
        heston.long_maturity_atm_vol(_params("ms02").to_p(0.3, provenance="t"))

    class Duck:
        kappa, theta, xi, rho, v0 = SETS["ms02"]

    assert_close(heston.long_maturity_atm_vol(Duck()), G7["ms02"]["sigma_inf"], rtol=1e-11)
    with pytest.raises(ValueError, match="return_info"):
        heston.long_maturity_atm_vol(_params("ms02"), return_info="yes")
