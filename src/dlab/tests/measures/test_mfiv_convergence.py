"""MFIV convergence: discretization order, truncation convergence, Heston cross-checks
(contract §3.4 G13-G16; ERRATA VS-03, VS-10, VS-14, HP-09, HP-20).

Discretization and truncation are tested separately (HP-20): a fixed wide range with dK -> 0
(O(dK^2), biased HIGH) and a fixed fine dK with the range widening (the truncation estimate < 0
and -> 0). Goldens: ``_p5_oracle`` (strips on its own BS prices, the Heston expected variance,
the Lewis-oracle G14/G15/G16 constants).
"""
import math

import numpy as np
import pytest

from dlab import measures
from dlab.models import heston
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)
G13 = O.GOLDENS["G13"].values
G1415 = O.GOLDENS["G14,G15"].values
G16 = O.GOLDENS["G16"].values


def _mfiv_bs(K, *, S_=S, T_=T, r=R, q=Q, sig=SIG, **kw):
    K = np.asarray(K, float)
    F = S_ * math.exp((r - q) * T_)
    C, P = O.bs(S_, K, T_, r, sig, q, "call"), O.bs(S_, K, T_, r, sig, q, "put")
    return measures.mfiv_from_prices(K, C, P, T=T_, F=F, DF=math.exp(-r * T_), **kw)


@pytest.mark.replication
def test_discretization_order_two_g13():
    """Replication (exact; ERRATA VS-03 clarification, VS-14): on the fixed range [50, 200), dK 5 /
    2.5 / 1 / .5 / .25, strip - sigma^2 = +8.533e-4 ... +2.020e-6 (biased HIGH; it contains the fixed
    -2.6e-9 truncation term of [50, 200)); log-log slope 2 +- 0.15 for that series and for the
    reported discretization estimate."""
    dks = G13["dK"]
    errs, ests = [], []
    for dk in dks:
        res = _mfiv_bs(np.arange(50.0, 200.0, dk))
        errs.append(res.strip_variance - SIG**2)
        ests.append(res.discretization_estimate)
    assert_close(errs, G13["strip_minus_sigma2"], rtol=1e-7)
    assert all(e > 0.0 for e in errs)
    assert abs(loglog_slope(dks, errs) - 2.0) <= 0.15
    assert all(e > 0.0 for e in ests)
    assert abs(loglog_slope(dks, ests) - 2.0) <= 0.15
    assert_close(ests, G13["pure_discretization"], rtol=0.05)


def test_truncation_converges_to_zero_from_below():
    """dK .5 fixed, the range widening around F on flat BS: the quantity is the truncation
    estimate (equivalently the oracle's covered-cells quad - full quad), not strip - sigma^2, which
    turns positive once |truncation| < the +8.09e-6 discretization bias. It is < 0 and increases
    monotonically to 0; it matches the oracle's true truncation (rtol 1e-6)."""
    widths = (12.0, 16.0, 20.0, 25.0, 30.0, 40.0)
    tr = []
    for w in widths:
        K = np.arange(100.0 - w, 100.0 + w + 1e-9, 0.5)
        res = _mfiv_bs(K)
        tr.append(res.truncation_estimate)
        true = O.mfiv_error_split(K, S, T, R, Q, SIG)["truncation"]
        assert_close(res.truncation_estimate, true, rtol=1e-6, label=f"w={w}")
    tr = np.asarray(tr)
    assert np.all(tr < 0.0)
    assert np.all(np.diff(tr) > 0.0)
    assert abs(tr[-1]) < 1e-2 * abs(tr[0])
    wide = _mfiv_bs(np.arange(20.0, 400.0, 0.5))
    assert wide.strip_variance - SIG**2 > 0.0 and wide.truncation_estimate <= 0.0


@pytest.mark.replication
def test_hp09_flat_narrow_strip_saturates():
    """Replication (exact; ERRATA HP-09, HP-20): flat BS (sigma .2, T .5, r .03, q 0) on [80, 125]
    dK .5: the error saturates at -1.4334e-3 (G14)."""
    K = np.arange(80.0, 125.0 + 1e-9, 0.5)
    res = _mfiv_bs(K, r=0.03, q=0.0)
    assert_close(res.strip_variance - SIG**2, G1415["flat_80_125_dK05_error"], rtol=1e-8)


def _heston_mfiv(K, *, T_, r, q, **kw):
    """Heston chain with puts priced DIRECTLY (never by parity; ERRATA VS-10 hazard)."""
    C = np.asarray(heston.price(S, K, T_, r, q, "call", **kw).price, float)
    P = np.asarray(heston.price(S, K, T_, r, q, "put", **kw).price, float)
    return measures.mfiv_from_prices(K, C, P, T=T_, F=S * math.exp((r - q) * T_), DF=math.exp(-r * T_))


@pytest.mark.replication
def test_hp09_heston_cross_check():
    """Replication (approximate; ERRATA HP-09, HP-20): Heston kappa 2, theta .04, xi .6, rho -.7,
    v0 .06, tau .5, r .03, q 0, dK .5. E[int v]/tau = 0.0526424112 (oracle closed form); MFIV - E
    is +8.087e-6 on [10, 600] (atol 2e-5) and -3.218e-4 on [50, 200] (rtol 5%)."""
    kw = dict(kappa=2.0, theta=0.04, xi=0.6, rho=-0.7, v0=0.06)
    E = O.heston_expected_variance(0.5, 2.0, 0.04, 0.06)
    assert_close(E, G1415["heston_E_int_v"], rtol=1e-12)
    assert_close(E, 0.0526424112, atol=1e-10)
    wide = _heston_mfiv(np.arange(10.0, 600.0 + 1e-9, 0.5), T_=0.5, r=0.03, q=0.0, **kw)
    assert_close(wide.strip_variance - E, G1415["heston_mfiv_minus_E"][(10.0, 600.0)], atol=2e-5)
    assert abs(wide.strip_variance - E) < 2e-5
    mid = _heston_mfiv(np.arange(50.0, 200.0 + 1e-9, 0.5), T_=0.5, r=0.03, q=0.0, **kw)
    assert_close(mid.strip_variance - E, G1415["heston_mfiv_minus_E"][(50.0, 200.0)], rtol=0.05)
    assert mid.truncation_estimate < 0.0


@pytest.mark.replication
def test_vs10_heston_strip_sits_above_atm_iv():
    """Replication (approximate; ERRATA VS-10): Heston kappa 2, theta = v0 .04, xi .8, rho 0, T 1,
    r = q = 0, arange(20, 400, .5), puts priced directly: strip 0.0399970 (sqrt 0.19999) vs ATM IV
    0.17482 (oracle G16): strip within 1e-5 of 0.04 and strip vol > ATM IV + 0.02."""
    res = _heston_mfiv(np.arange(20.0, 400.0, 0.5), T_=1.0, r=0.0, q=0.0,
                       kappa=2.0, theta=0.04, xi=0.8, rho=0.0, v0=0.04)
    assert_close(res.strip_variance, 0.04, atol=1e-5)
    assert_close(res.strip_variance, G16["strip"], rtol=1e-8)
    assert math.sqrt(res.strip_variance) > G16["atm_iv"] + 0.02
