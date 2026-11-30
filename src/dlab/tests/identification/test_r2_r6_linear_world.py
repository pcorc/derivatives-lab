"""ID-G4 / ID-G5: R2 bucket gamma and the R6 shadow-gamma test in the linear spot-vol world (contract §7.2; ID5).

Deterministic world (ID-G4): S0 100, sigma0 .18, s -0.8, eta 0, dt 1/252, dS/S in +-{.25, .5, 1, 1.5, 2}%, K/S0
{.90, .95, 1, 1.05, 1.10} x tau {10, 30, 90} sessions. Goldens from ``_p8_oracle.ident.linear_world`` (own BSM and
explicit sums): per bucket gamma_bs, gamma_sh, gamma_hat and its classical SE at rtol 1e-8; Corr(gamma_hat, gamma_bs)
0.864676 and Corr(gamma_hat, gamma_sh) 0.999379; the printed cell K/S0 1, 30 sessions. Acceptance bands of the
contract: per-bucket |gamma_hat/gamma_sh - 1| <= 0.10, Corr(gamma_hat, gamma_sh) >= 0.99, improvement >= 0.1.

beta routes (ID5, GV-30): a float (label "P"); a SkewBeta-shaped object (``.rule``, ``.beta``, ``.measures``): its
label "Q-model:smile_dynamics:<rule>" is carried by beta and the R6 fields; an object without ``.rule`` raises
naming spot_vol_beta; a ``greeks.shadow.SpotVolBeta`` from ``trailing_spot_vol_beta`` is accepted ("P").

MC version (ID-G5): eta sd 0.5 vol points per session scaled by sqrt(h A), 4000 pairs per bucket (moves drawn here
with numpy), horizons 1 h and 1 d: correlation thresholds as ID-G4 (the oracle's own MC run documents 0.8556 ->
1.0000 and 0.8658 -> 0.9992; no z-band, ID5).

Sources: Phase 8 interface contract §0.3 ID5, §7.2 (ID-G4, ID-G5); SPEC_GREEKS §3.6, §3.7 R2, R6; ERRATA GV-05,
GV-30.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from dlab.attribution.identification import identify
from dlab.attribution.panel import build_pairs
from dlab.attribution.synthetic import simulate_linear_spot_vol_world
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

A = 252.0
M_EDGES = [0.875, 0.925, 0.975, 1.025, 1.075, 1.125]
T_EDGES = np.array([0.0, 20.0, 60.0, 120.0]) / A


def _world(**over):
    kw = dict(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0, moves=O.LINEAR_MOVES,
              moneyness=O.LINEAR_MONEYNESS, taus_sessions=O.TAUS_SESSIONS, dt=1 / A)
    kw.update(over)
    return simulate_linear_spot_vol_world(**kw)


def _pairs(w, horizon="1d"):
    return build_pairs(w, horizons=(horizon,), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)


@pytest.fixture(scope="module")
def det():
    ps = _pairs(_world())
    return ps, identify(ps, regressions=("R2", "R6"), cov="classical", spot_vol_beta=-0.8)


def test_bucket_estimates_match_the_oracle(det):
    _, rep = det
    ref = O.linear_world()
    r2, r6 = rep.r2["1d"], rep.r6["1d"]
    assert len(r2["buckets"]) == 15 and list(r2["buckets"]) == list(range(15))      # moneyness-major, then tau
    assert_close(r2["gamma_bs"], ref["gamma_bs"], rtol=1e-8, label="gamma_bs")
    assert_close(r6["gamma_shadow"], ref["gamma_sh"], rtol=1e-8, label="gamma_sh")
    assert_close(r2["gamma_hat"], ref["gamma_hat"], rtol=1e-8, label="gamma_hat")
    assert_close(r2["se"], ref["se"], rtol=1e-8, label="se")
    assert_close(r2["corr_bs"], ref["corr_bs"], rtol=1e-8)
    assert_close(r6["corr_shadow"], ref["corr_sh"], rtol=1e-8)
    g = O.GOLDENS["ID-G4"].values
    assert abs(r2["corr_bs"] - 0.864676) < 5e-7 and abs(r6["corr_shadow"] - 0.999379) < 5e-7
    i = ref["keys"].index(O.G4_CELL)
    assert_close([r2["gamma_bs"][i], r6["gamma_shadow"][i], r2["gamma_hat"][i]],
                 [0.06420485, 0.06309947, 0.06386542], atol=5e-9)
    assert_close(r2["gamma_hat"], g["gamma_hat"], rtol=1e-8)


def test_shadow_gamma_acceptance_bands(det):
    _, rep = det
    r2, r6 = rep.r2["1d"], rep.r6["1d"]
    rel = np.abs(np.asarray(r2["gamma_hat"]) / np.asarray(r6["gamma_shadow"]) - 1.0)
    assert np.all(rel <= 0.10), rel
    assert r6["corr_shadow"] >= 0.99 and r6["corr_shadow"] - r6["corr_bs"] >= 0.1 and r6["improved"] is True
    assert rep.beta == -0.8 and rep.beta_source == "float"
    assert rep.measures["beta"] == ("P",) and rep.measures["r6"] == ("Q", "P")


def test_skewbeta_shaped_object_carries_its_rule_label(det):
    ps, ref = det
    skew = types.SimpleNamespace(rule="sticky_local_vol", beta=-0.8, tau=30 / A, K=100.0, k=0.0, skew=-0.8,
                                 measures={"skew": ("Q-model-free",), "beta": ("Q-model:smile_dynamics:sticky_local_vol",)})
    rep = identify(ps, regressions=("R2", "R6"), cov="classical", spot_vol_beta=skew)
    lab = "Q-model:smile_dynamics:sticky_local_vol"
    assert rep.beta_source == "skew" and rep.rule == "sticky_local_vol"
    assert rep.measures["beta"] == (lab,) and rep.measures["r6"] == ("Q", lab)
    assert rep.r6["1d"]["beta_label"] == lab
    assert_close(rep.r6["1d"]["gamma_shadow"], ref.r6["1d"]["gamma_shadow"], rtol=1e-15)
    for bad in (types.SimpleNamespace(beta=-0.8, measures={"beta": (lab,)}),
                types.SimpleNamespace(rule="", beta=-0.8, measures={"beta": (lab,)}),
                types.SimpleNamespace(rule="sticky_local_vol", beta=-0.8)):
        with pytest.raises(ValueError, match="spot_vol_beta"):
            identify(ps, regressions=("R6",), spot_vol_beta=bad)
    with pytest.raises(ValueError, match="spot_vol_beta"):
        identify(ps, regressions=("R6",))


def test_real_skewbeta_from_a_surface_is_accepted(det):
    """Wiring: a genuine ``vol.surface.SkewBeta`` instance takes the duck-typed route."""
    from dlab.vol.surface import SkewBeta

    ps, ref = det
    sb = SkewBeta(rule="sticky_strike", tau=30 / A, K=100.0, k=0.0, skew=-0.1, beta=0.0,
                  measures={"skew": ("Q-model-free",), "beta": ("Q-model:smile_dynamics:sticky_strike",)},
                  units={"beta": "vol per unit return"})
    rep = identify(ps, regressions=("R2", "R6"), cov="classical", spot_vol_beta=sb)
    assert rep.measures["beta"] == ("Q-model:smile_dynamics:sticky_strike",)
    assert_close(rep.r6["1d"]["gamma_shadow"], ref.r2["1d"]["gamma_bs"], rtol=1e-14)   # beta 0: Gamma_sh = Gamma


def test_spot_vol_beta_from_history_is_accepted(det):
    from dlab.greeks.shadow import trailing_spot_vol_beta

    ps, _ = det
    rng = np.random.default_rng(5)
    ret = 0.01 * rng.standard_normal(80)
    spot = 100.0 * np.cumprod(np.r_[1.0, 1.0 + ret])
    iv = 0.18 + np.r_[0.0, np.cumsum(-0.8 * ret)]
    svb = trailing_spot_vol_beta(spot, iv, window=60)
    rep = identify(ps, regressions=("R2", "R6"), cov="classical", spot_vol_beta=svb)
    assert rep.beta_source == "spot_vol_beta" and rep.measures["beta"] == ("P",)
    assert_close(rep.beta, svb.latest, rtol=1e-15)
    assert rep.r6["1d"]["corr_shadow"] >= 0.99


@pytest.mark.parametrize("horizon", ["1h", "1d"])
def test_mc_linear_world_correlations(horizon):
    h = O.HORIZONS[horizon]
    rng = np.random.default_rng({"1h": 101, "1d": 202}[horizon])
    moves = 0.18 * np.sqrt(h) * rng.standard_normal(4000)
    w = _world(moves=moves, eta_sd=0.005 * np.sqrt(h * A), dt=h, seed=7)
    rep = identify(_pairs(w, horizon), regressions=("R2", "R6"), spot_vol_beta=-0.8)
    r2, r6 = rep.r2[horizon], rep.r6[horizon]
    assert int(np.min(r2["n"])) == 4000
    # ID-G5 asserts the correlation thresholds only: the per-bucket ratio carries MC noise and the remainder bias
    # (the oracle's own 1 d run is 8.5% off in its deep-OTM short bucket); the median is a sanity check
    rel = np.abs(np.asarray(r2["gamma_hat"]) / np.asarray(r6["gamma_shadow"]) - 1.0)
    assert float(np.median(rel)) <= 0.05, rel
    assert r6["corr_shadow"] >= 0.99 and r6["corr_shadow"] - r2["corr_bs"] >= 0.1
    doc = O.GOLDENS["ID-G5"].values[horizon]
    assert doc["corr_sh"] >= 0.99 and doc["corr_sh"] - doc["corr_bs"] >= 0.1         # the oracle's own MC run
