"""B4 shared test data and helpers for the GARCH-family tests (Phase 6 B4; oracle-addition override).

Everything here is built from the G0-garch oracle (``dlab.tests._p6_oracle.garch``) or in-test numpy, never from the
code under test (``dlab.volforecast.garch`` / ``ewma`` / ``estimation``):

* ``sample(name)``: cached, read-only, oracle-simulated decimal return samples (loop simulator, seeded):

  =========  =====================================================================  =========
  name       model (oracle ``simulate``)                                            n
  =========  =====================================================================  =========
  garch      GARCH(1,1)-normal (1e-6, .08, .90), ``default_rng(0)`` (G-BIC / G-RECOV seed 0)  5000
  gjr        GJR(1,1)-normal (1e-6, α .03, γ .09, β .90), ``default_rng(2)``         5000
  t6         GARCH(1,1)-t ν 6 (1e-6, .08, .90), ``default_rng(1)``                    5000
  scale      GARCH(1,1)-normal, ``default_rng(11)`` (G-SCALE data)                    2000
  vf3        GARCH(1,1)-normal, ``default_rng(12)`` (VF3 look-ahead data)              500
  trend      0.01·exp(t/500)·z, z ~ N(0, 1) ``default_rng(21)``: a variance trend no    3000
             stationary GARCH fits (P̂ is driven to its bound; the "IGARCH-like" sample)
  =========  =====================================================================  =========

* ``okw(spec)``: the oracle keyword arguments (p, o, q, dist, mean) of a spec-like object;
* ``fixed_fit(...)``: a hand-built ``FitResult`` (the public type) carrying a chosen origin state, so closed-form
  forecast goldens (σ²_{t+1} = 2σ̄², the GARCH(2,2) history) can be fed to ``garch.forecast``.

Sources: Phase 6 interface contract §1.4 (golden sources), §5.4, §13.4; the task brief's oracle-addition override.
"""
from __future__ import annotations

import functools
from typing import Any

import numpy as np

from dlab.tests._p6_oracle import garch as O
from dlab.volforecast.base import FitResult

__all__ = ["sample", "okw", "fixed_fit", "GARCH", "GJR", "GARCH_T6"]

GARCH = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
GJR = {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90}
GARCH_T6 = {**GARCH, "nu": 6.0}


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=float)
    a.setflags(write=False)
    return a


@functools.lru_cache(maxsize=None)
def sample(name: str) -> np.ndarray:
    """A cached, read-only oracle-simulated return sample (module docstring)."""
    if name == "garch":
        r = O.simulate(1e-6, (0.08,), (), (0.90,), 5000, rng=np.random.default_rng(0))[0]
    elif name == "gjr":
        r = O.simulate(1e-6, (0.03,), (0.09,), (0.90,), 5000, rng=np.random.default_rng(2))[0]
    elif name == "t6":
        r = O.simulate(1e-6, (0.08,), (), (0.90,), 5000, rng=np.random.default_rng(1), dist="t", nu=6.0)[0]
    elif name == "scale":
        r = O.simulate(1e-6, (0.08,), (), (0.90,), 2000, rng=np.random.default_rng(11))[0]
    elif name == "vf3":
        r = O.simulate(1e-6, (0.08,), (), (0.90,), 500, rng=np.random.default_rng(12))[0]
    elif name == "trend":
        z = np.random.default_rng(21).standard_normal(3000)
        r = 0.01 * np.exp(np.arange(3000) / 500.0) * z
    else:
        raise KeyError(name)
    return _ro(r)


def okw(spec: Any) -> dict[str, Any]:
    """Oracle keyword arguments of a spec-like object (``p``, ``o``, ``q``, ``dist``, ``mean``)."""
    return {"p": spec.p, "o": spec.o, "q": spec.q, "dist": spec.dist, "mean": spec.mean}


def fixed_fit(spec: Any, params: dict, *, eps_tail, sigma2_tail, sigma2_next: float, backcast: float,
              origin: Any = None) -> FitResult:
    """A converged ``FitResult`` whose in-sample path ends with the given residuals / variances (chronological,
    last element at the origin): ``std_resid = eps / sqrt(sigma2)``. Moments are computed with the oracle."""
    e = np.asarray(eps_tail, dtype=float)
    s2 = np.asarray(sigma2_tail, dtype=float)
    mom = O.moments(params, **okw(spec))
    names = tuple(params)
    return FitResult(
        model_id=spec.model_id, spec=spec, params=dict(params), se={}, se_nonrobust={}, se_robust={},
        cov_type="none", loglik=0.0, aic=0.0, bic=0.0, nobs=e.size, k=len(names), sigma2=s2,
        std_resid=e / np.sqrt(s2), sigma2_next=float(sigma2_next), converged=True, boundary={},
        near_integrated=False, persistence=mom["persistence"], unconditional_variance=mom["unconditional_variance"],
        half_life=mom["half_life"], kappa_minus=mom["kappa_minus"], scale=1.0, backcast=float(backcast),
        origin=e.size - 1 if origin is None else origin, point_in_time=True, lookahead=None)
