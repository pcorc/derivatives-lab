"""Standard errors of the GARCH-family QMLE (Phase 6 contract VF5, §5.3, §5.4; gate G4).

Rows covered:

* **Hessian SE vs the oracle at the same optimum** (rtol 1e-4): the non-robust (inverse observed information) and
  Bollerslev-Wooldridge robust SEs of ``garch.fit`` equal ``_p6_oracle.garch.standard_errors`` evaluated at the
  library's estimate, for GARCH-normal, GJR-normal (planted γ .09, so no parameter sits near 0 where finite
  differences lose ≈ 1e-3 to roundoff), GARCH-t and a constant mean (μ step in units of the RMS, both sides);
* SE(μ) keeps 1e-6 when |μ| is small against the RMS (regression: the step was relative to |μ|);
* ``se`` is ``se_robust`` by default (as the ``arch`` package) and ``se_nonrobust`` with ``cov_type="nonrobust"``;
  the robust / non-robust ordering is not asserted (contract §5.4);
* the covariance matrices in ``diagnostics`` are symmetric and their diagonals are the squared SEs (natural units,
  ω by s², μ by s);
* a non-negative-definite information matrix gives NaN SEs with ``se_status`` (never a silent number);
* the SE recipe (Richardson-extrapolated four-point Hessian at relative steps 1e-4 on the SCALED parameters) agrees
  within 1e-4 with an in-test Hessian of the oracle log-likelihood in NATURAL (unscaled decimal) parameters: the
  scaling and its map-back do not change the SEs.

Golden sources: ``dlab.tests._p6_oracle.garch.standard_errors`` (independent implementation of the VF5 recipe on
its own scaled problem) and in-test numpy differences of ``O.loglik``.

Sources: Phase 6 interface contract §0.3 VF4, VF5, §5.3, §5.4; SPEC_GREEKS §3.9; ERRATA GV-27.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import garch as O
from dlab.tests.volforecast._oracle_b4 import okw, sample
from dlab.volforecast import estimation as E
from dlab.volforecast import garch as G

CASES = [(G.GarchSpec(), "garch"), (G.GarchSpec(o=1), "gjr"), (G.GarchSpec(dist="t"), "t6"),
         (G.GarchSpec(mean="constant"), "garch")]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.fixture(scope="module")
def fits():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return {(spec, name): G.fit(sample(name), spec) for spec, name in CASES}


def _mu_steps(f, r, h_mu):
    """``rel_h`` / ``rel_s`` of the oracle with the μ step ``h_mu`` (and ``h_mu`` / 10) in units of the RMS, the
    scale of μ on the scaled problem; the oracle's default step 1e-4 |μ_x| puts 2e-4 of rounding noise in SE(μ)."""
    mu_x = max(abs(f.params["mu"]) / float(np.std(r)), 1e-3)
    rel = np.array([h_mu / mu_x if k == "mu" else 1e-4 for k in f.params])
    return {"rel_h": rel, "rel_s": 0.1 * rel}


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0].model_id}-{c[0].mean}")
def test_standard_errors_match_the_oracle_at_the_same_optimum(case, fits):
    spec, name = case
    f = fits[case]
    assert f.diagnostics["se_status"] == "ok"
    steps = _mu_steps(f, np.asarray(sample(name)), 1e-4) if spec.mean == "constant" else {}
    o = O.standard_errors(sample(name), f.params, **okw(spec), **steps)
    for key in f.params:
        assert_close(f.se_nonrobust[key], o["se_nonrobust"][key], rtol=1e-4, label=f"non-robust {key}")
        assert_close(f.se_robust[key], o["se_robust"][key], rtol=1e-4, label=f"robust {key}")
    assert dict(f.se) == dict(f.se_robust) and f.cov_type == "robust"


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0].model_id}-{c[0].mean}")
def test_covariance_matrices_are_consistent_with_the_ses(case, fits):
    f = fits[case]
    names = f.diagnostics["param_names"]
    assert tuple(names) == tuple(f.params)
    for kind in ("robust", "nonrobust"):
        C = np.asarray(f.diagnostics[f"cov_{kind}"])
        assert C.shape == (len(names), len(names))
        assert_close(C, C.T, rtol=1e-12, atol=1e-30, label=f"{kind} symmetric")
        se = np.array([getattr(f, f"se_{kind}")[k] for k in names])
        assert_close(np.sqrt(np.diag(C)), se, rtol=1e-14, label=f"{kind} diagonal")


@pytest.mark.parametrize("mu_x", [1e-3, 1e-4])
def test_mu_se_is_accurate_when_the_mean_is_small_against_the_rms(mu_x):
    """SE(μ) with |μ|/s ≪ 1 equals the oracle Hessian taken with a μ step of 1e-3 RMS (measured <= 3.4e-8). With a
    step relative to |μ| (1e-7 RMS here) the second difference was rounding noise: 1.6e-5 to 2.7e-3 relative."""
    r = np.asarray(sample("garch"))
    r = r - r.mean() + mu_x * r.std()
    spec = G.GarchSpec(mean="constant")
    f = G.fit(r, spec)
    o = O.standard_errors(r, f.params, **okw(spec), **_mu_steps(f, r, 1e-3))
    assert_close(f.se_nonrobust["mu"], o["se_nonrobust"]["mu"], rtol=1e-6, label="non-robust mu")
    assert_close(f.se_robust["mu"], o["se_robust"]["mu"], rtol=1e-6, label="robust mu")


def test_nonrobust_cov_type():
    r = sample("garch")
    a = G.fit(r, cov_type="nonrobust")
    assert a.cov_type == "nonrobust" and dict(a.se) == dict(a.se_nonrobust)


def test_omega_and_mu_ses_are_mapped_back_to_decimal_units(fits):
    """SE(ω) is in decimal² per session and SE(μ) in decimal per session: on the c-scaled sample they scale by c²
    and c (a pure unit check on top of the oracle comparison)."""
    spec = G.GarchSpec(mean="constant")
    f = fits[(spec, "garch")]
    g = G.fit(100.0 * np.asarray(sample("garch")), spec)
    assert_close(g.se_nonrobust["omega"] / 1e4, f.se_nonrobust["omega"], rtol=1e-3)
    assert_close(g.se_nonrobust["mu"] / 100.0, f.se_nonrobust["mu"], rtol=1e-3)
    assert_close(g.se_nonrobust["beta[1]"], f.se_nonrobust["beta[1]"], rtol=1e-3)


def test_not_negative_definite_information_gives_nan_with_status(monkeypatch):
    monkeypatch.setattr(E, "_hessian", lambda f, th, h: np.zeros((th.size, th.size)))
    f = G.fit(sample("vf3"))
    assert f.diagnostics["se_status"] == "hessian_not_negative_definite"
    assert all(math.isnan(v) for v in f.se_nonrobust.values())
    assert all(math.isnan(v) for v in f.se_robust.values())
    assert f.converged is True


def test_hessian_recipe_against_a_small_step_reference(fits):
    """Non-robust SEs from an independent in-test Hessian of the ORACLE log-likelihood in natural (decimal)
    parameters (four-point central differences, relative step 1e-4, Richardson) agree with the library within
    1e-4."""
    spec, name = CASES[0]
    f = fits[(spec, name)]
    r = np.asarray(sample(name))
    names = tuple(f.params)
    th = np.array([f.params[k] for k in names])

    def ll(t):
        return O.loglik(r, dict(zip(names, t)), method="lfilter")

    def hess(h):
        k = th.size
        H = np.empty((k, k))
        for i in range(k):
            for j in range(i, k):
                ei = np.zeros(k)
                ej = np.zeros(k)
                ei[i], ej[j] = h[i], h[j]
                H[i, j] = H[j, i] = (ll(th + ei + ej) - ll(th + ei - ej) - ll(th - ei + ej)
                                     + ll(th - ei - ej)) / (4.0 * h[i] * h[j])
        return H

    h = 1e-4 * np.abs(th)
    H = (4.0 * hess(h) - hess(2.0 * h)) / 3.0
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    assert_close(np.array([f.se_nonrobust[k] for k in names]), se, rtol=1e-4)
