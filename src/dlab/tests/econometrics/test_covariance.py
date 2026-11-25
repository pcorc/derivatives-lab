"""``dlab.econometrics.covariance`` substrate: the backcast weight rule (gate G1a; contract §0.3 VF3, §2.2).

Equation (the ``arch`` backcast rule, contract VF3): w_i = λ^i / Σ_{j<m} λ^j, i = 0 … m − 1, m = min(τ, n),
τ = 75, λ = 0.94 by default; the backcast is Σ_i w_i ε²_{i+1} (``volforecast.recursions.backcast``, B4) and
Σ_{1|0} of ``ewma_cov`` (G1). Golden: ``_p6_oracle.econ.backcast_weights`` (a Python-float loop),
rtol 1e-14; the geometric closed form λ^i (1 − λ)/(1 − λ^m) is a second route.

The sample / EWMA covariance and PSD-repair rows of contract §2.4 (G-COV, PSD) land with gate G1.

Sources: Phase 6 contract §0.3 VF3, §2.2; IMPLEMENTATION_PLAN §7 (arch-compatible backcast).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.econometrics.covariance import BACKCAST_LAMBDA, BACKCAST_TAU, backcast_weights
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ


def test_defaults_are_the_arch_rule():
    assert BACKCAST_TAU == econ.BACKCAST_TAU == 75
    assert_close(BACKCAST_LAMBDA, econ.BACKCAST_LAMBDA, rtol=1e-15)


@pytest.mark.parametrize("n", [1, 2, 10, 74, 75, 76, 500, 10_000])
def test_matches_the_oracle_and_the_closed_form(n):
    w = backcast_weights(n)
    m = min(75, n)
    assert w.shape == (m,) and w.dtype == np.float64
    assert_close(w, econ.backcast_weights(n), rtol=1e-14)
    lam = 0.94
    closed = lam ** np.arange(m) * (1.0 - lam) / (1.0 - lam ** m)
    assert_close(w, closed, rtol=1e-13)
    assert_close(w.sum(), 1.0, rtol=1e-15)


@pytest.mark.parametrize("tau, lam", [(10, 0.94), (75, 0.5), (200, 0.99), (5, 1.0)])
def test_tau_and_lambda_keywords(tau, lam):
    w = backcast_weights(500, tau=tau, lam=lam)
    assert_close(w, econ.backcast_weights(500, tau=tau, lam=lam), rtol=1e-14)
    if lam == 1.0:
        assert_close(w, np.full(tau, 1.0 / tau), rtol=1e-15)


def test_returns_a_fresh_array():
    a = backcast_weights(100)
    a[0] = 0.0
    assert_close(backcast_weights(100)[0], econ.backcast_weights(100)[0], rtol=1e-14)


@pytest.mark.parametrize("args, kw, name", [
    ((0,), {}, "n"), ((-1,), {}, "n"), ((10.0,), {}, "n"), ((True,), {}, "n"),
    ((10,), {"tau": 0}, "tau"), ((10,), {"tau": 2.5}, "tau"),
    ((10,), {"lam": 0.0}, "lam"), ((10,), {"lam": 1.5}, "lam"), ((10,), {"lam": float("nan")}, "lam"),
    ((10,), {"lam": float("inf")}, "lam"), ((10,), {"lam": True}, "lam"),
])
def test_refusals_name_the_argument(args, kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        backcast_weights(*args, **kw)
