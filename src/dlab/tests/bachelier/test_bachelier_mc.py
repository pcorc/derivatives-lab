"""Monte Carlo cross-checks of the Bachelier core on exact ABM paths (Phase 8 contract §2.2 BA-G18; BA.C12).

``paths.simulate_paths(model="abm", mu=0, measure="Q", r=q, q=q)``: the driftless arithmetic Brownian motion
of the paper's fair-game measure (V2: an ABM Q label needs r = q, so mu = r - q = 0). Checks, each cell with
its own seed (``independent_seeds``) and a Bonferroni z over the cells of the test:
* terminal mean X0 and variance sigma_n^2 T;
* MC call / put prices vs the closed form (``_p8_oracle.bachelier.price_erfcx``) and the library pricer;
* Brownian-bridge barrier (BA-13): a step whose endpoint is at or above c is touched (weight 0, hit True);
  otherwise the survival weight is prod (1 - exp(-2 (c - x_k)(c - x_k+1)/(sigma_n^2 dt))) (``bridge_cross_prob``,
  deterministic given the paths), and the MC touch frequency matches 2(1 - Phi(c/sigma_T)) (``touch_prob``).

Sources: SPEC_bachelier_1900 §3.7 (first passage), §6.2; catalog BA.C12; ERRATA BA-13; contract §0.2 V2,
§2.2 BA-G18; ERRATA ME-21 (independent seeds, Bonferroni).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.models.paths import BarrierSpec, simulate_paths
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.tests._p8_oracle import bachelier as O

Q_RATE = 0.03
N_PATHS = 100_000


def _abm(X0, T, sigma_n, n_steps, seed, barrier=None):
    return simulate_paths(X0, T, n_steps, N_PATHS, model="abm", mu=0.0, sigma=sigma_n, measure="Q", r=Q_RATE,
                          q=Q_RATE, seed=seed, barrier=barrier)


_TERMINAL = [(100.0, 1.0, 20.0), (-0.5, 1.0, 0.8), (0.0, 0.25, 3.0)]


def test_terminal_mean_and_variance():
    seeds = independent_seeds(len(_TERMINAL), base=8101)
    est, se, truth = [], [], []
    for (X0, T, sn), rng in zip(_TERMINAL, seeds):
        p = _abm(X0, T, sn, 1, rng)
        assert p.measure == "Q"
        x = p.paths[:, -1]
        n = x.size
        var_true = sn * sn * T
        est += [float(np.mean(x)), float(np.var(x, ddof=1))]
        se += [float(np.sqrt(var_true / n)), float(var_true * np.sqrt(2.0 / (n - 1)))]
        truth += [X0, var_true]
    assert_mc_within(est, se, truth, n_tests=len(est), label="terminal moments")


_PRICE_CELLS = [(100.0, K, 1.0, 20.0, right) for K in (80.0, 100.0, 125.0) for right in ("call", "put")] + \
    [(-0.5, -1.0, 1.0, 0.8, "call"), (-0.5, -1.0, 1.0, 0.8, "put")]


def test_mc_prices_match_the_closed_form():
    seeds = independent_seeds(len(_PRICE_CELLS), base=8102)
    est, se, truth = [], [], []
    for (F, K, T, sn, right), rng in zip(_PRICE_CELLS, seeds):
        x = _abm(F, T, sn, 1, rng).paths[:, -1]
        w = 1.0 if right == "call" else -1.0
        pay = np.maximum(w * (x - K), 0.0)
        est.append(float(np.mean(pay)))
        se.append(float(np.std(pay, ddof=1) / np.sqrt(pay.size)))
        ref = O.price_erfcx(F, K, T, sn, right)
        assert_close(bachelier.price_forward(F, K, T, sn, right).price, ref, rtol=1e-13, label="pricer")
        truth.append(ref)
    assert_mc_within(est, se, truth, n_tests=len(est), label="MC prices")


def test_bridge_touch_rule_and_weights_are_the_exact_bridge_product():
    X0, T, sn, c, n_steps = 0.0, 1.0, 1.0, 1.0, 16
    p = _abm(X0, T, sn, n_steps, independent_seeds(1, base=8103)[0], BarrierSpec(level=c, side="up"))
    paths, w, hit = p.paths, p.barrier.survival_weight, p.barrier.hit
    dt = T / n_steps
    # BA-13: an endpoint at or above c is a touch (weight exactly 0 and hit True)
    grid_touch = np.any(paths >= c, axis=1)
    assert grid_touch.any() and (~grid_touch).any()
    assert np.all(w[grid_touch] == 0.0) and np.all(hit[grid_touch])
    # otherwise the weight is the product of the exact bridge non-crossing probabilities (oracle)
    sub = paths[~grid_touch]
    pk = O.bridge_cross_prob(sub[:, :-1], sub[:, 1:], c, sn, dt)
    assert_close(w[~grid_touch], np.prod(1.0 - pk, axis=1), rtol=1e-12, atol=1e-15, label="bridge weight")


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_mc_touch_probability_matches_reflection(c):
    """E[1 - weight] = P(max_{t <= T} X_t >= c) = 2(1 - Phi(c / sigma_T)) exactly at any n_steps (bridge),
    the sampled hit frequency too; grid-only monitoring underestimates it."""
    T, sn, n_steps = 1.0, 1.0, 8
    rng = independent_seeds(3, base=8104)[[0.5, 1.0, 2.0].index(c)]
    p = _abm(0.0, T, sn, n_steps, rng, BarrierSpec(level=c, side="up"))
    truth = O.touch_prob(c, sn, T)
    one_minus_w = 1.0 - p.barrier.survival_weight
    hits = p.barrier.hit.astype(float)
    est = [float(one_minus_w.mean()), float(hits.mean())]
    se = [float(one_minus_w.std(ddof=1) / np.sqrt(N_PATHS)), float(hits.std(ddof=1) / np.sqrt(N_PATHS))]
    assert_mc_within(est, se, [truth, truth], n_tests=6, label=f"touch c={c}")
    grid_only = float(np.mean(np.any(p.paths >= c, axis=1)))
    assert grid_only < truth


def test_q_label_requires_zero_drift_for_abm():
    with pytest.raises(ValueError):
        simulate_paths(0.0, 1.0, 1, 10, model="abm", mu=0.01, sigma=1.0, measure="Q", r=Q_RATE, q=Q_RATE)
