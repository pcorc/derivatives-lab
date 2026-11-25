"""Continuous log-contract quadrature (contract §3.1, §3.4 G11; catalog VS.C05; ERRATA VS-02, VS-09).

The integrand prices come from ``_p5_oracle`` (own BSM, own Merton series); the targets are closed
forms: sigma^2 for BS, sigma^2 + 2 lam (m - 1 - mu_J) for Merton (r-independent).
"""
import math

import numpy as np
import pytest

from dlab import measures
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)


def _bs_otm(k):
    return O.bs(S, k, T, R, SIG, Q, "put" if k < F_G11 else "call")


@pytest.mark.replication
def test_log_contract_bs_g11():
    """Replication (exact; ERRATA VS-02): the continuous strip on BS prices is sigma^2 = 0.04
    (atol 1e-10, G11)."""
    res = measures.log_contract_variance(_bs_otm, F=F_G11, T=T, DF=DF_G11, measure="Q")
    assert isinstance(res, measures.QuadratureVariance)
    assert_close(res.variance, O.GOLDENS["G11"].values["log_contract_quad"], atol=1e-10)
    assert_close(res.variance, O.log_contract_quad(_bs_otm, F_G11, T, R), rtol=1e-11)
    assert type(res.variance) is float and type(res.abserr) is float
    assert 0.0 <= res.abserr < 1e-9
    assert res.measure == "Q"
    d = res.diagnostics
    assert_close(2.0 / (T * DF_G11) * (d["put_integral"] + d["call_integral"]), res.variance, rtol=1e-15)
    for name in ("variance", "abserr"):
        assert name in res.units


@pytest.mark.replication
def test_log_contract_merton_jump_bias():
    """Replication (exact; ERRATA VS-09): Merton lam .5, mu_J -.05, delta .15, sigma .2, T .5:
    sigma^2 + 2 lam (m - 1 - mu_J) = 0.051991177 (atol 1e-10); the label is the caller's."""
    lam, mu_j, delta = 0.5, -0.05, 0.15
    # kmax 25 instead of the oracle's default ~73 terms (runtime): lam' T = 0.24, so the Poisson
    # tail beyond k = 25 has probability < 1e-40
    otm = lambda k: O.merton_series(S, k, T, 0.0, SIG, 0.0, lam, mu_j, delta,  # noqa: E731
                                    "put" if k < S else "call", kmax=25)
    res = measures.log_contract_variance(otm, F=S, T=T, DF=1.0, measure="Q-model:merton")
    target = O.merton_strip_variance(SIG, lam, mu_j, delta)
    assert_close(target, 0.051991177, atol=1e-9)
    assert_close(res.variance, target, atol=1e-10)
    assert res.measure == "Q-model:merton"


@pytest.mark.parametrize("label", ["P", "traded", "P-forecast:garch", "Q-model: x", "q"])
def test_measure_must_be_a_valid_q_label(label):
    with pytest.raises(ValueError, match="measure"):
        measures.log_contract_variance(_bs_otm, F=F_G11, T=T, DF=DF_G11, measure=label)


@pytest.mark.parametrize("kwargs, match", [
    (dict(F=0.0), "forward F"), (dict(F=np.inf), "forward F"), (dict(T=0.0), "T"),
    (dict(DF=0.0), "discount factor DF"), (dict(DF=np.nan), "discount factor DF"),
    (dict(epsabs=-1.0), "epsabs"), (dict(epsrel=0.0), "epsrel"),
])
def test_input_policy(kwargs, match):
    args = dict(F=F_G11, T=T, DF=DF_G11, measure="Q")
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        measures.log_contract_variance(_bs_otm, **args)
    with pytest.raises(ValueError, match="otm_price"):
        measures.log_contract_variance(0.04, F=F_G11, T=T, DF=DF_G11, measure="Q")


def test_non_finite_price_raises():
    def bad(k):
        return math.nan if k > 150.0 else _bs_otm(k)
    with pytest.raises(ValueError, match="otm_price"):
        measures.log_contract_variance(bad, F=F_G11, T=T, DF=DF_G11, measure="Q")


def test_array_returning_callable_is_accepted():
    res = measures.log_contract_variance(lambda k: np.array([_bs_otm(k)]), F=F_G11, T=T, DF=DF_G11,
                                         measure="Q-model-free")
    assert_close(res.variance, 0.04, atol=1e-10)
