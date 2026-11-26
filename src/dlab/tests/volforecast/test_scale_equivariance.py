"""Scale equivariance of the GARCH-family likelihood and QMLE (Phase 6 contract VF4, §5.4 G-SCALE; ERRATA GV-10).

Rows covered:

* **G-SCALE at fixed parameters**: ℓ(c·r; c²ω, cμ) − ℓ(r; ω, μ) = −n ln c for GARCH, GJR and std-t (n 2000,
  c 100: −9210.3403719762; atol 1e-8 on ℓ), through ``filter_variance``; the σ² path scales by c² and the
  standardized residuals are unchanged;
* **fitted**: the log-likelihood of the c-scaled fit equals the base fit's ℓ − n ln c (atol 1e-6), and the
  mapped-back parameters (ω/c², μ/c; α, γ, β, ν unchanged) agree within 1e-3·SE (never at rtol 1e-6: SLSQP
  stopping noise is ≈ 1e-7 relative, larger for ν), for c = 100 and c = 0.01, zero and constant mean;
* the internal RMS scale ``FitResult.scale`` scales by c, and ``bic_pct`` = BIC + 2n ln 100 equals the BIC of the
  ×100 fit (GV-10).

Golden sources: −n ln c by in-test arithmetic; the oracle's stored G-SCALE values (``_p6_oracle.garch``); the
oracle log-likelihood at the scaled parameters.

Sources: Phase 6 interface contract §0.3 VF4, §5.4 (G-SCALE); SPEC_GREEKS §6 A11, §7.2 P9; ERRATA GV-10.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import garch as O
from dlab.tests.volforecast._oracle_b4 import GARCH, GJR, okw, sample
from dlab.volforecast import garch as G

G_SCALE = O.GOLDENS["G-SCALE"]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _scaled(params, c):
    out = dict(params)
    out["omega"] = params["omega"] * c * c
    if "mu" in out:
        out["mu"] = params["mu"] * c
    return out


@pytest.mark.parametrize("spec, params", [
    (G.GarchSpec(), GARCH), (G.GarchSpec(o=1), GJR), (G.GarchSpec(dist="t"), {**GARCH, "nu": 7.0}),
    (G.GarchSpec(mean="constant"), {"mu": 2e-4, **GARCH}),
], ids=["garch", "gjr", "std-t", "constant"])
def test_g_scale_at_fixed_parameters(spec, params):
    r = np.asarray(sample("scale"))
    c = G_SCALE.setup["c"]
    a = G.filter_variance(r, spec, params)
    b = G.filter_variance(c * r, spec, _scaled(params, c))
    minus_n_ln_c = -r.size * math.log(c)
    assert_close(b.loglik - a.loglik, minus_n_ln_c, atol=1e-8, label="l(c r) - l(r)")
    assert_close(b.loglik - a.loglik, G_SCALE.values["minus_n_ln_c"], atol=1e-8, label="stored")
    assert_close(b.loglik - a.loglik, float(G_SCALE.printed["minus_n_ln_c"]), atol=1e-9 * 1e4, label="printed")
    assert_close(b.sigma2, c * c * a.sigma2, rtol=1e-13, label="sigma2 scales by c^2")
    assert_close(b.std_resid, a.std_resid, rtol=1e-12, atol=1e-14, label="std_resid invariant")
    assert_close(a.loglik, O.loglik(r, params, **okw(spec)), rtol=1e-12, label="oracle loglik")


FIT_CASES = [(G.GarchSpec(), "scale"), (G.GarchSpec(o=1), "gjr"), (G.GarchSpec(dist="t"), "t6"),
             (G.GarchSpec(mean="constant"), "scale")]


@pytest.mark.parametrize("c", [100.0, 0.01])
@pytest.mark.parametrize("case", FIT_CASES, ids=lambda x: f"{x[0].model_id}-{x[0].mean}")
def test_g_scale_fitted(case, c):
    spec, name = case
    r = np.asarray(sample(name))
    if name != "scale":
        r = r[:2000]
    a = G.fit(r, spec)
    b = G.fit(c * r, spec)
    assert a.converged and b.converged
    assert_close(b.loglik, a.loglik - r.size * math.log(c), atol=1e-6, label="fitted loglik")
    assert_close(b.scale, c * a.scale, rtol=1e-13, label="RMS scale")
    unit = {"omega": c * c, "mu": c}
    for k in a.params:
        se = a.se_nonrobust[k]
        assert math.isfinite(se) and se > 0
        assert abs(b.params[k] / unit.get(k, 1.0) - a.params[k]) <= 1e-3 * se, (k, b.params[k], a.params[k], se)


def test_bic_pct_is_the_bic_of_the_x100_fit():
    r = np.asarray(sample("scale"))
    a = G.fit(r)
    b = G.fit(O.PCT_SCALE * r)
    assert_close(a.diagnostics["bic_pct"], b.bic, atol=2e-6, label="bic_pct vs x100 BIC")
    assert_close(a.diagnostics["bic_pct"], O.bic_pct(a.bic, r.size), rtol=1e-14, label="oracle bic_pct")
