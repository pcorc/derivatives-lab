"""Parameter recovery of the GARCH-family QMLE on simulated data (Phase 6 contract §5.4 G-RECOV; ERRATA GV-27).

Planted values (correctly specified models; bands on ``FitResult.se_nonrobust``, the reader's setting):
GARCH-normal (ω 1e-6, α .08, β .90); GARCH-t (1e-6, .08, .90, ν 6); GJR-normal (ω 1e-6, α .03, γ .09, β .90);
n 5000 after a burn-in of 500; data from the oracle's loop simulator (``_p6_oracle.garch.simulate``) with
``independent_seeds``.

* **non-slow**: 3 models × 3 seeds = 33 parameter cells; every |θ̂ − θ| ≤ z_B(33, .01)·SE (z_B(33, .01) =
  3.6127, recomputed). A per-fit z_B(3, .01) over 33 cells would fail about 10.4% of the time (GV-27);
* **slow**: 60 seeds per model. Joint count (all parameters of a fit within z_B(k, .01), k its parameter count)
  ≥ 57/60 per model (P(Binomial(60, .99) ≥ 57) = 0.997), and per-parameter 2-SE coverage ≥ the exact binomial
  lower quantile at level .01/m for p = 0.9545, n 60 (0.85 at m 11). Measured (reader): coverage 0.967 / 0.950 /
  0.950, joint 59–60/60.

The planted values are the goldens; the band constants come from ``O.recovery_bands`` (recomputed). Synthetic
recovery may use the library to fit (that is what is tested); the data come from the oracle.

Sources: Phase 6 interface contract §5.4 (G-RECOV), Appendix A; SPEC_GREEKS §9.5; catalog GV.C17 ("true params
within 2 SE at n = 5000", corrected by GV-27); ERRATA GV-27.
"""
from __future__ import annotations

import warnings

import pytest

from dlab.tests._helpers import bonferroni_z, independent_seeds
from dlab.tests._p6_oracle import garch as O
from dlab.volforecast import garch as G

G_RECOV = O.GOLDENS["G-RECOV"]
MODELS = {
    "garch_normal": (G.GarchSpec(), {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}),
    "garch_t": (G.GarchSpec(dist="t"), {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90, "nu": 6.0}),
    "gjr_normal": (G.GarchSpec(o=1), {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90}),
}


def _simulate(params, spec, gen):
    d = O.unpack(params, p=spec.p, o=spec.o, q=spec.q, dist=spec.dist, mean=spec.mean)
    return O.simulate(d["omega"], d["alpha"], d["gamma"], d["beta"], G_RECOV.setup["n"], rng=gen,
                      burn=G_RECOV.setup["burn"], dist=spec.dist, nu=d["nu"])[0]


def _z_scores(model, gen):
    spec, planted = MODELS[model]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        f = G.fit(_simulate(planted, spec, gen), spec)
    assert f.converged and f.diagnostics["se_status"] == "ok", (model, f.diagnostics["message"])
    return {k: (f.params[k] - planted[k]) / f.se_nonrobust[k] for k in planted}


def test_band_constants():
    b = O.recovery_bands()
    assert abs(bonferroni_z(33, 0.01) - b["z_B_cells"]) < 1e-12
    assert abs(b["z_B_cells"] - G_RECOV.values["z_B_cells"]) < 1e-12
    assert b["coverage_floor"] == G_RECOV.values["coverage_floor"] == 0.85


def test_g_recov_all_33_cells_within_the_bonferroni_band():
    gens = independent_seeds(9, base=20261125)
    zmax = bonferroni_z(33, 0.01)
    worst = []
    for i, model in enumerate(MODELS):
        for j in range(3):
            z = _z_scores(model, gens[3 * i + j])
            worst.append(max(abs(v) for v in z.values()))
            assert all(abs(v) <= zmax for v in z.values()), (model, j, z)
    assert len(worst) == 9


@pytest.mark.slow
@pytest.mark.parametrize("model", list(MODELS))
def test_g_recov_coverage_over_60_seeds(model):
    b = O.recovery_bands()
    spec, planted = MODELS[model]
    k = len(planted)
    zk = bonferroni_z(k, 0.01)
    gens = independent_seeds(60, base=20261126 + list(MODELS).index(model))
    joint = 0
    inside2 = {key: 0 for key in planted}
    for gen in gens:
        z = _z_scores(model, gen)
        joint += all(abs(v) <= zk for v in z.values())
        for key, v in z.items():
            inside2[key] += abs(v) <= 2.0
    assert joint >= G_RECOV.setup["joint_min"], (model, joint)
    for key, cnt in inside2.items():
        assert cnt / 60.0 >= b["coverage_floor"], (model, key, cnt)
