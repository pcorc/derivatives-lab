"""Cross-check of the GARCH family against the `arch` package (Phase 6 contract §5.4 [stats] oracle row; VF3, VF4,
GV-10, GV-27). Skip-gated: `arch` is a test oracle only (``[stats]`` extra, decision D2), never a golden source.

Every model is built as the `arch` package's ``arch_model(100*r, mean="Zero" | "Constant", vol="GARCH", p, o, q,
dist="normal" | "t", rescale=False)`` with every keyword explicit, on oracle-simulated decimal returns
(``_oracle_b4``) scaled to percent; parameters map ω_pct = 1e4·ω_dec, μ_pct = 100·μ_dec (α, γ, β, ν unchanged).
Each third-party call runs inside ``warnings.catch_warnings()`` with ``simplefilter("ignore")`` so that only dlab
code faces ``-W error``.

Rows (contract §5.4):

(i)   ``fix(params)`` conditional variance / 1e4 equals ``filter_variance`` at the same decimal parameters
      (rtol 1e-10). `arch` 9.0's ``fix`` accepts no ``backcast=``; it takes the backcast from the residuals at its
      starting values (r − r̄ for a constant mean), so this row compares both backcast rules as well;
(ii)  the fixed-parameter log-likelihood: ℓ_dec = ℓ_pct + n ln 100 (rtol 1e-10; ERRATA GV-10);
(iii) fitted parameters within 0.05·SE and the log-likelihood within 1e-6 relative of ``fit(disp="off")``, for
      GARCH(1,1) and GJR(1,1) with the normal law and GARCH(1,1) with the t law (on t data);
(iv)  ``mean="Constant"`` GARCH(1,1)-normal: fitted μ and parameters within 0.05·SE and the log-likelihood
      within 1e-6 relative; together with row (i) on a constant mean this pins VF3's fixed-at-start backcast
      (the alternative, a backcast re-taken from r − μ̂, moves ℓ by far more than the row (ii) tolerance).

`arch` conventions reported by these tests (contract §13.4 asks each to be confirmed or refuted; measured on
arch 9.0.0, numpy 2.5.5, scipy 1.18.1):

* backcast τ = min(75, n), λ = 0.94 weights normalized to 1: **confirmed** (σ² paths equal to ≈ 1e-15);
* GJR pre-sample ε²·1(ε<0) = bc/2: **confirmed** (GJR rows equal to ≈ 1e-15);
* variance bounds (`arch` clips σ² into loose data-based bounds): **not binding** on these samples (exact
  equality of the paths; a binding bound would break row (i));
* constant-mean backcast from r − r̄ at the starting μ, held fixed in the fit: **confirmed** (rows (i), (iv));
* robust (sandwich) SEs: `arch`'s agree with the library's within 2e-3 relative (a different numerical
  Hessian; reported, the contract does not require SE agreement with `arch`).

Sources: Phase 6 interface contract §0.1 D2, §0.3 VF3–VF5, §5.4, §13.4; IMPLEMENTATION_PLAN.md §7 (`arch` as
oracle only); ERRATA GV-10, GV-27, MS-32.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

arch_univariate = pytest.importorskip("arch.univariate")

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p6_oracle import garch as O  # noqa: E402
from dlab.tests.volforecast._oracle_b4 import GARCH, GJR, sample  # noqa: E402
from dlab.volforecast import garch as G  # noqa: E402

pytestmark = pytest.mark.stats_oracle

PCT = O.PCT_SCALE
UNIT = {"omega": PCT * PCT, "mu": PCT}


def _arch_model(r, spec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return arch_univariate.arch_model(PCT * np.asarray(r), mean="Zero" if spec.mean == "zero" else "Constant",
                                          vol="GARCH", p=spec.p, o=spec.o, q=spec.q,
                                          dist="normal" if spec.dist == "normal" else "t", rescale=False)


def _pct(params, spec):
    return np.array([params[k] * UNIT.get(k, 1.0) for k in spec.param_names])


FIXED = [
    (G.GarchSpec(), "garch", GARCH),
    (G.GarchSpec(o=1), "gjr", GJR),
    (G.GarchSpec(dist="t"), "t6", {**GARCH, "nu": 6.0}),
    (G.GarchSpec(o=1, dist="t"), "gjr", {**GJR, "nu": 8.0}),
    (G.GarchSpec(mean="constant"), "garch", {"mu": 2e-4, **GARCH}),
]


@pytest.mark.parametrize("spec, name, params", FIXED, ids=lambda x: getattr(x, "model_id", None))
def test_fixed_parameter_variance_and_loglik(spec, name, params):
    r = np.asarray(sample(name))
    am = _arch_model(r, spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fx = am.fix(_pct(params, spec))
        vol = np.asarray(fx.conditional_volatility, dtype=float)
        ll_pct = float(fx.loglikelihood)
    lib = G.filter_variance(r, spec, params)
    assert_close(vol ** 2 / (PCT * PCT), lib.sigma2, rtol=1e-10, label="(i) sigma2")
    assert_close(ll_pct + r.size * math.log(PCT), lib.loglik, rtol=1e-10, label="(ii) loglik dec = pct + n ln 100")


def test_constant_mean_backcast_rule_is_pinned():
    """Row (i)/(ii) on a constant mean use the backcast of r − r̄ in both libraries; the alternative rule (a
    backcast of r − μ) moves ℓ by far more than rtol 1e-10, so the agreement pins the rule."""
    r = np.asarray(sample("garch"))
    params = {"mu": 2e-4, **GARCH}
    alt = O.loglik(r, params, mean="constant", bc=O.backcast(r - params["mu"]))
    lib = G.filter_variance(r, G.GarchSpec(mean="constant"), params).loglik
    assert abs(alt - lib) > 1e-8 * abs(lib)


FITTED = [(G.GarchSpec(), "garch"), (G.GarchSpec(o=1), "gjr"), (G.GarchSpec(dist="t"), "t6"),
          (G.GarchSpec(mean="constant"), "garch")]


@pytest.mark.parametrize("spec, name", FITTED, ids=lambda x: getattr(x, "model_id", None))
def test_fitted_parameters_and_loglik(spec, name):
    r = np.asarray(sample(name))
    am = _arch_model(r, spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off")
        ap = {k: float(res.params[k]) / UNIT.get(k, 1.0) for k in spec.param_names}
        ase = {k: float(res.std_err[k]) / UNIT.get(k, 1.0) for k in spec.param_names}
        ll_dec = float(res.loglikelihood) + r.size * math.log(PCT)
        flag = int(res.convergence_flag)
    assert flag == 0
    f = G.fit(r, spec)
    assert f.converged
    assert_close(f.loglik, ll_dec, rtol=1e-6, label="(iii) loglik")
    for k in spec.param_names:
        assert abs(f.params[k] - ap[k]) <= 0.05 * f.se[k], (k, f.params[k], ap[k], f.se[k])
        assert_close(ase[k], f.se_robust[k], rtol=2e-3, label=f"robust SE {k} (reported)")
